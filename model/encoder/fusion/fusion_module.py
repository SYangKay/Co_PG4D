# fusion_module.py

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

from mmengine.registry import MODELS

from .gaussian_coord_transform import transform_gaussians_to_ego
import spconv.pytorch as spconv


@MODELS.register_module()
class GaussianFusion(nn.Module):
    """
    多场景多车 Gaussian 融合模块（不做复杂算法，只做“按 scene 合并 CAV 的 gaussians”）.

    输入:
        - representation: list[dict]，来自 encoder 的输出
            每个元素 rep_i 至少包含:
                rep_i['gaussian']: 一个 GaussianPrediction 对象，属性包括:
                    .means:     [N_total_cav, N_gauss, 3]
                    .scales:    [N_total_cav, N_gauss, 3]
                    .rotations: [N_total_cav, N_gauss, 4]
                    .semantics: [N_total_cav, N_gauss, C_sem]
                    .opacities: [N_total_cav, N_gauss, 1]

        - metas: dict，来自你的 results_ego['metas']，至少包含:
            metas['batch_id_list']: list[int]，长度 = N_total_cav，每个 CAV 属于哪个 scene (0 ~ B-1)
            metas['voxel_xyz']:      [B, X, Y, Z, 3]
            metas['voxel_labels']:   [B, X, Y, Z]
            metas['voxel_cam_mask']: [B, X, Y, Z]

    输出:
        - scene_representations: List[List[dict]]，长度 = num_scenes
            每个元素是该 scene 的 representation（仍然是 list[dict]，每层一个 {'gaussian': ...}）

        - scene_metas: List[dict]，长度 = num_scenes
            每个元素是该 scene 的 metas（包含 voxel_xyz / voxel_labels / voxel_cam_mask），
            这里对每个 scene 都保留 batch 维度 = 1，方便直接丢给 GaussianHead。
    """

    def __init__(
        self,
        scene_id_key: str = "batch_id_list",
        voxel_xyz_key: str = "voxel_xyz",
        voxel_label_key: str = "voxel_labels",
        voxel_mask_key: str = "voxel_cam_mask",
        apply_loss_type="random_1",
        spconv_in_channels: int = 64,
        spconv_embed_channels: int = 64,
        spconv_kernel_size: int = 3,
        grid_size=None,
        pc_range=None,
        grid_resolution=None,
        liner_lifting_in_dim=29,
        liner_lifting_out_dim=64,
        refine_head_out_dim=23,
        opacity_thresh=0.05
    ):
        super().__init__()
        self.scene_id_key = scene_id_key
        self.voxel_xyz_key = voxel_xyz_key
        self.voxel_label_key = voxel_label_key
        self.voxel_mask_key = voxel_mask_key
        self.layer = spconv.SparseSequential(
                spconv.SubMConv3d(spconv_in_channels, spconv_embed_channels, spconv_kernel_size, 1, (spconv_kernel_size - 1) // 2),
                nn.LayerNorm(spconv_embed_channels),
                nn.ReLU(True),
                spconv.SubMConv3d(spconv_embed_channels, spconv_embed_channels, spconv_kernel_size, 1, (spconv_kernel_size - 1) // 2),
                nn.LayerNorm(spconv_embed_channels),
                nn.ReLU(True),
                spconv.SubMConv3d(spconv_embed_channels, spconv_embed_channels, spconv_kernel_size, 1, (spconv_kernel_size - 1) // 2),
                nn.LayerNorm(spconv_embed_channels),
                nn.ReLU(True),
            )  
        if apply_loss_type == 'all':
            self.apply_loss_type = 'all'
        elif 'random' in apply_loss_type:
            self.apply_loss_type = 'random'
            self.random_apply_loss_layers = int(apply_loss_type.split('_')[1])
        elif 'fixed' in apply_loss_type:
            self.apply_loss_type = 'fixed'
            self.fixed_apply_loss_layers = [int(item) for item in apply_loss_type.split('_')[1:]]
            print(f"Supervised fixed layers: {self.fixed_apply_loss_layers}")
        else:
            raise NotImplementedError
        self.single_grid_size = grid_size
        self.single_voxel_range = pc_range
        self.grid_resolution = grid_resolution

        self.q_raw_dim = liner_lifting_in_dim          
        self.q_embed_dim = liner_lifting_out_dim
        self.refine_out_dim = refine_head_out_dim

        self.opacity_thresh = opacity_thresh

        self.linear_lifting = nn.Sequential(
            nn.Linear(self.q_raw_dim, self.q_embed_dim, bias=True),
            nn.LayerNorm(self.q_embed_dim),
            nn.ReLU(inplace=True),
        )

        # refine head
        self.refine_head = nn.Sequential(
            nn.LayerNorm(liner_lifting_out_dim),
            nn.Linear(liner_lifting_out_dim, refine_head_out_dim),
        )

        # gates (可学习标量)
        self.w_mean = nn.Parameter(torch.tensor(0.0),requires_grad=False)
        self.w_scale = nn.Parameter(torch.tensor(0.0),requires_grad=False)
        self.w_rot = nn.Parameter(torch.tensor(0.0),requires_grad=False)
        self.w_sem = nn.Parameter(torch.tensor(0.0),requires_grad=False)

        self.max_delta_mean = 0.5    # meters
        self.max_delta_log_scale = 0.2

    def forward(
        self,
        representation: List[Dict],
        metas: Dict,
        **kwargs
    ):
        input_dict = self.get_input(
            representation=representation,
            metas=metas,
            **kwargs
        )

        scene_metas = input_dict['scene_metas']
        g_refined_list = []
        for num_scene in range(len(input_dict['Q_raw'])):

            relat_cav_pos = input_dict['scene_metas'][num_scene]['cav_pos']-input_dict['scene_metas'][num_scene]['cav_pos'][0]
            loss_voxel_mask = self.build_loss_mask_obb(  
                voxel_xyz=input_dict['scene_metas'][num_scene]['voxel_xyz'],
                relat_cav_pos=relat_cav_pos,
                single_pc_range=self.single_voxel_range,
                co_pc_range=self.co_voxel_range
            )
            features_s = input_dict['features'][num_scene]
            Q_raw_s = input_dict['Q_raw'][num_scene]
            N_gaussian_scene, _ = features_s.shape

            means = Q_raw_s[..., :3]
            scales = Q_raw_s[..., 3:6]
            rotations = Q_raw_s[..., 6:10]
            semantics = Q_raw_s[..., 10:23]
            opacities = Q_raw_s[..., 23:24]
            anchor_xyz = means
            co_voxel_range = torch.tensor(
                self.co_voxel_range,
                device=anchor_xyz.device,
                dtype=anchor_xyz.dtype,
            )

            spatial_shape = (co_voxel_range[3:] - co_voxel_range[:3]) / self.grid_resolution
            spatial_shape = spatial_shape.to(torch.int64).tolist()
            indices_f = anchor_xyz - co_voxel_range[None, :3]
            indices_f = indices_f / self.grid_resolution # bg, 3
            indices = torch.floor(indices_f).to(torch.int32)

            # filter valid
            X,Y,Z = spatial_shape
            valid = (
                (indices[:,0] >= 0) & (indices[:,0] < X) &
                (indices[:,1] >= 0) & (indices[:,1] < Y) &
                (indices[:,2] >= 0) & (indices[:,2] < Z)
            )
            indices = indices[valid]
            features_s = features_s[valid]

            N_gaussian_scene_valid = indices.shape[0]

            # batch_size只能是1
            batched_indices = torch.cat([
                torch.arange(1, device=indices.device, dtype=torch.int32).reshape(
                1, 1, 1).expand(-1, N_gaussian_scene_valid, -1).flatten(0, 1), indices], dim=-1)

            spconv_input = spconv.SparseConvTensor(
                features_s, # N_gauss, C_sem
                indices=batched_indices, # N_gauss, 4
                spatial_shape=spatial_shape,
                batch_size=1)

            Q_fused = self.layer(spconv_input)
            Q_fused = Q_fused.features
            delta = self.refine_head(Q_fused)

            delta_full = torch.zeros(
                (N_gaussian_scene, delta.shape[-1]),
                device=delta.device,
                dtype=delta.dtype
            )
            delta_full[valid] = delta
            delta_mean   = delta_full[:, 0:3]
            delta_scale  = delta_full[:, 3:6]
            delta_rot    = delta_full[:, 6:10]
            delta_sem    = delta_full[:, 10:23]

            # 更新 gaussian 参数
            delta_mean = torch.tanh(delta_mean) * self.max_delta_mean
            means_new = means + self.w_mean * delta_mean
            log_scale = torch.log(scales + 1e-6)
            delta_log_scale = torch.clamp(
                delta_scale, 
                -self.max_delta_log_scale,
                self.max_delta_log_scale
            )
            log_scale_new = log_scale + self.w_scale * delta_log_scale
            scales_new = torch.exp(log_scale_new)
            delta_rot = F.normalize(delta_rot, dim=-1)
            rotations_new = F.normalize(
                rotations + self.w_rot * delta_rot,
                dim=-1
            )
            sem_new = semantics + self.w_sem * delta_sem

            inside = (
                (means_new[:,0] > co_voxel_range[0]) & (means_new[:,0] < co_voxel_range[3]) &
                (means_new[:,1] > co_voxel_range[1]) & (means_new[:,1] < co_voxel_range[4]) &
                (means_new[:,2] > co_voxel_range[2]) & (means_new[:,2] < co_voxel_range[5])
            )

            # 用原来的 GaussianPrediction 类构一个“scene 级”的对象：
            GaussianClass = type(representation[0]['gaussian'])
            # 构造一个新的“scene 级” GaussianPrediction
            # 注意：GaussianPrediction 的构造函数是 (means, scales, rotations, opacities, semantics),增加维度的目的是保留batch 维度
            g_scene = GaussianClass(
                means=means_new[inside][None, :, :],
                scales=scales_new[inside][None, :, :],
                rotations=rotations_new[inside][None, :, :],
                opacities=opacities[inside][None, :, :],
                semantics=sem_new[inside][None, :, :],
            )
            g_refined_list.append(g_scene)
        
        return {
            "scene_representations": g_refined_list,
            "scene_metas": scene_metas,
            "loss_voxel_mask": loss_voxel_mask
        }

    def quat_mul(self, q1, q2):
        # q = q1 ⊗ q2
        x1, y1, z1, w1 = q1.unbind(-1)
        x2, y2, z2, w2 = q2.unbind(-1)

        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2

        return torch.stack([x, y, z, w], dim=-1)
    
    def get_input(
        self,
        representation: List[Dict],
        metas: Dict,
        **kwargs
    ) -> Tuple[List[List[Dict]], List[Dict]]:
        """
        Args:
            representation: encoder 输出的 representation 列表
            metas:          results_ego['metas']

        Returns:
            scene_representations, scene_metas
        """
        # ---------- 1. 基本检查 ----------
        assert isinstance(representation, (list, tuple)), \
            "representation 应该是 list[dict]，每个 dict 里有 'gaussian'。"
        assert len(representation) > 0, "representation 为空。"
        assert self.scene_id_key in metas, \
            f"metas 中缺少 '{self.scene_id_key}' (batch_id_list)。"
        batch_id_list = metas[self.scene_id_key]   # list[int]，长度 = N_total_cav

        # 取一个参考 gaussian，拿到 device
        ref_gaussian = representation[0]["gaussian"]
        device = ref_gaussian.means.device
        if isinstance(batch_id_list, torch.Tensor):
            batch_ids = batch_id_list.to(device=device, dtype=torch.long)
        else:
            batch_ids = torch.tensor(batch_id_list, device=device, dtype=torch.long)

        n_scenes = int(batch_ids.max().item()) + 1

        voxel_xyz = metas[self.voxel_xyz_key]       # [B, X, Y, Z, 3]
        voxel_labels = metas[self.voxel_label_key]  # [B, X, Y, Z]
        voxel_mask = metas[self.voxel_mask_key]     # [B, X, Y, Z]

        assert voxel_xyz.shape[0] == n_scenes, \
            f"voxel_xyz 第一维应是 num_scenes={n_scenes}，实际为 {voxel_xyz.shape[0]}"
        assert voxel_labels.shape[0] == n_scenes, \
            f"voxel_labels 第一维应是 num_scenes={n_scenes}，实际为 {voxel_labels.shape[0]}"
        assert voxel_mask.shape[0] == n_scenes, \
            f"voxel_cam_mask 第一维应是 num_scenes={n_scenes}，实际为 {voxel_mask.shape[0]}"

        # ---------- 2. 逐 scene 融合 gaussians 并投影到ego坐标 ----------
        scene_metas = []
        Q_raw = []
        features = []
        for s in range(n_scenes):
            num_decoder = len(representation)

            # 确定用哪些层
            if not self.training:
                apply_loss_layers = [num_decoder - 1]
            elif self.apply_loss_type == "all":
                apply_loss_layers = list(range(num_decoder))
            elif self.apply_loss_type == "random":
                if self.random_apply_loss_layers > 1:
                    apply_loss_layers = np.random.choice(num_decoder - 1, self.random_apply_loss_layers - 1, False)
                    apply_loss_layers = apply_loss_layers.tolist() + [num_decoder - 1]
                else:
                    apply_loss_layers = [num_decoder - 1]
            elif self.apply_loss_type == 'fixed':
                apply_loss_layers = self.fixed_apply_loss_layers
            else:
                raise NotImplementedError

            mask = (batch_ids == s)   # 哪些 CAV 属于这个 scene

            # 计算relative pose:[x, y, z, yaw_sin, yaw_cos]
            cav_pos = metas["cav_pos"][mask].to(device)  # [N_total_cav, 6]
            ego_pos = cav_pos[0, :]  # [1, 6]
            relat_pos_cav = cav_pos - ego_pos  # [N_cav_s, 6]
            relat_x_norm = relat_pos_cav[:, 0:1] / (self.single_voxel_range[3]-self.single_voxel_range[0])
            relat_y_norm = relat_pos_cav[:, 1:2] / (self.single_voxel_range[4]-self.single_voxel_range[1])
            relat_z_norm = relat_pos_cav[:, 2:3] / (self.single_voxel_range[5]-self.single_voxel_range[2])
            relat_yaw_sin = torch.sin(relat_pos_cav[:, 4:5] * np.pi / 180.0)
            relat_yaw_cos = torch.cos(relat_pos_cav[:, 4:5] * np.pi / 180.0)
            relat_pos_cav_norm = torch.cat([relat_x_norm, relat_y_norm, relat_z_norm, relat_yaw_sin, relat_yaw_cos], dim=-1)  # [N_cav_s, 5]

            ego_to_cav_projection = metas["ego_to_cav_projection"][mask]

            for idx in apply_loss_layers:

                g = representation[idx]["gaussian"]  # 原始多 CAV 的 GaussianPrediction
                means = g.means[mask]
                scales = g.scales[mask]
                rotations = g.rotations[mask]
                opacities = g.opacities[mask]
                semantics = g.semantics[mask]
                
                assert means.shape[1]==scales.shape[1]==rotations.shape[1]==opacities.shape[1]==semantics.shape[1], \
                    "GaussianPrediction 中各属性的 N_gauss 不匹配。"

                N_cav_s, N_gauss_cav = means.shape[:2]
                N_gauss_all = N_cav_s * N_gauss_cav

                relat_pos_expand = relat_pos_cav_norm[:, None, :].expand(
                    N_cav_s, N_gauss_cav, 5
                ).reshape(N_gauss_all, 5)
                # 投影到 ego 坐标系
                means, rotations = transform_gaussians_to_ego(
                    means, rotations,
                    cav_pos=cav_pos,     # (N_cav,6) 包括 ego 在第 0 个
                    yaw_sign=1.0         # 如果仍然左右颠倒，就改成 -1.0
                )

                comm_roi = {
                    'x' : [self.co_voxel_range[0]+2,self.co_voxel_range[3]-2],
                    'y' : [self.co_voxel_range[1],self.co_voxel_range[4]],
                    'z' : [self.co_voxel_range[2],self.co_voxel_range[5]],
                }

                means, scales, rotations, opacities, semantics, relat_pos_expand = \
                    prune_gaussians_per_cav(
                        means=means,
                        scales=scales,
                        rotations=rotations,
                        opacities=opacities,
                        semantics=semantics,
                        relat_pos_cav_norm=relat_pos_cav_norm,
                        opacity_thresh=self.opacity_thresh,
                        roi=comm_roi,
                    )
                # flatten：-> [1, N_cav_s * N_gauss, ...]
                # means = means.reshape(N_cav_s * N_gauss_cav, 3)
                # scales = scales.reshape(N_cav_s * N_gauss_cav, 3)
                # rotations = rotations.reshape(N_cav_s * N_gauss_cav, 4)
                # semantics = semantics.reshape(N_cav_s * N_gauss_cav, semantics.shape[-1])
                # opacities = opacities.reshape(N_cav_s * N_gauss_cav, 1)

                Q_raw_s = torch.cat([
                    means,             # (N,3)
                    scales,            # (N,3)
                    rotations,         # (N,4)
                    semantics,         # (N,13)
                    opacities,         # (N,1)
                    relat_pos_expand,  # (N,5)
                ], dim=-1)             # (N,29)
                features_s = self.linear_lifting(Q_raw_s)   # (N, 64)
                Q_raw.append(Q_raw_s)
                features.append(features_s)

            metas_s = {
                "voxel_xyz": voxel_xyz[s : s + 1],          # [1, X, Y, Z, 3]
                "voxel_labels": voxel_labels[s : s + 1],    # [1, X, Y, Z]
                "voxel_cam_mask": voxel_mask[s : s + 1],    # [1, X, Y, Z]
                "cav_pos": cav_pos,                         # [N_cav_s, 6]
                "is_fused": True,
            }
            # scene_representations.append(rep_s)
            scene_metas.append(metas_s)

        return {
            'scene_metas': scene_metas,
            'Q_raw': Q_raw,
            'features': features,
        }
    
    def build_loss_mask_obb(
        self,
        voxel_xyz,        # [1,X,Y,Z,3]
        relat_cav_pos,          # [N_cav,6]
        single_pc_range,
        co_pc_range,
    ):
        voxel = voxel_xyz[0]   # [X,Y,Z,3]
        x,y,z = voxel[...,0], voxel[...,1], voxel[...,2]

        # ego co_pc_range
        co_mask = (
            (x >= co_pc_range[0]) & (x <= co_pc_range[3]) &
            (y >= co_pc_range[1]) & (y <= co_pc_range[4]) &
            (z >= co_pc_range[2]) & (z <= co_pc_range[5])
        )

        cav_union_mask = torch.zeros_like(co_mask, dtype=torch.bool)

        for i in range(relat_cav_pos.shape[0]):
            pts_cav = self.rotate_to_cav_frame(voxel, relat_cav_pos[i])

            cx, cy, cz = pts_cav[...,0], pts_cav[...,1], pts_cav[...,2]
            cav_mask = (
                (cx >= single_pc_range[0]) & (cx <= single_pc_range[3]) &
                (cy >= single_pc_range[1]) & (cy <= single_pc_range[4]) &
                (cz >= single_pc_range[2]) & (cz <= single_pc_range[5])
            )
            cav_union_mask |= cav_mask

        return (co_mask & cav_union_mask)[None].float()


    def rotate_to_cav_frame(self, points, cav_pos):
        """
        points: [X,Y,Z,3] ego frame
        cav_pos: [6] (x,y,z,roll,yaw,pitch), yaw in rad or deg
        """
        yaw = cav_pos[4]
        if yaw.abs().max() > np.pi:  # 如果是 degree
            yaw = yaw * np.pi / 180.0

        cos_y = torch.cos(-yaw)
        sin_y = torch.sin(-yaw)

        R = torch.tensor([
            [cos_y, -sin_y, 0.0],
            [sin_y,  cos_y, 0.0],
            [0.0,    0.0,   1.0],
        ], device=points.device, dtype=points.dtype)

        t = cav_pos[:3]

        pts = points - t
        pts = torch.matmul(pts, R.T)
        return pts
def prune_gaussians_per_cav(
    means,
    scales,
    rotations,
    opacities,
    semantics,
    relat_pos_cav_norm,
    opacity_thresh: float,
    roi=None,
):
    """
    Per-CAV Gaussian pruning (opacity + optional ROI), then flatten to scene-level.

    means      : [N_cav, N_gauss, 3]
    scales     : [N_cav, N_gauss, 3]
    rotations  : [N_cav, N_gauss, 4]
    opacities  : [N_cav, N_gauss, 1]
    semantics  : [N_cav, N_gauss, C]
    relat_pos_cav_norm : [N_cav, 5]
    """

    means_list, scales_list = [], []
    rotations_list, opacities_list, semantics_list = [], [], []
    relat_pos_list = []

    N_cav = means.shape[0]

    for i in range(N_cav):
        means_i = means[i]          # [N_gauss, 3]
        scales_i = scales[i]
        rotations_i = rotations[i]
        opacities_i = opacities[i]  # [N_gauss, 1]
        semantics_i = semantics[i]

        # ---- opacity pruning ----
        keep = opacities_i.squeeze(-1) > opacity_thresh  # [N_gauss]

        # ---- optional ROI pruning (ego frame) ----
        if roi is not None:
            x_min, x_max = roi["x"]
            y_min, y_max = roi["y"]
            z_min, z_max = roi["z"]
            roi_mask = (
                (means_i[:, 0] >= x_min) & (means_i[:, 0] <= x_max) &
                (means_i[:, 1] >= y_min) & (means_i[:, 1] <= y_max) &
                (means_i[:, 2] >= z_min) & (means_i[:, 2] <= z_max)
            )
            keep = keep & roi_mask

        if keep.sum() == 0:
            continue

        means_k = means_i[keep]
        scales_k = scales_i[keep]
        rotations_k = rotations_i[keep]
        opacities_k = opacities_i[keep]
        semantics_k = semantics_i[keep]

        means_list.append(means_k)
        scales_list.append(scales_k)
        rotations_list.append(rotations_k)
        opacities_list.append(opacities_k)
        semantics_list.append(semantics_k)

        n_keep = keep.sum()
        relat_pos_list.append(
            relat_pos_cav_norm[i:i+1].expand(n_keep, -1)
        )

    if len(means_list) == 0:
        # 返回空 tensor（防止 torch.cat 报错）
        device = means.device
        C = semantics.shape[-1]
        return (
            torch.empty((0, 3), device=device),
            torch.empty((0, 3), device=device),
            torch.empty((0, 4), device=device),
            torch.empty((0, 1), device=device),
            torch.empty((0, C), device=device),
            torch.empty((0, relat_pos_cav_norm.shape[-1]), device=device),
        )

    return (
        torch.cat(means_list, dim=0),
        torch.cat(scales_list, dim=0),
        torch.cat(rotations_list, dim=0),
        torch.cat(opacities_list, dim=0),
        torch.cat(semantics_list, dim=0),
        torch.cat(relat_pos_list, dim=0),
    )


