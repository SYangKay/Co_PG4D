import numpy as np
import torch, torch.nn as nn

from mmengine.registry import MODELS
from .base_head import BaseTaskHead
from ..utils.utils import get_rotation_matrix


@MODELS.register_module()
class GaussianHead(BaseTaskHead):
    def __init__(
        self, 
        single_train=False,
        init_cfg=None,
        apply_loss_type=None,
        num_classes=13,
        empty_args=None,
        with_empty=False,
        cuda_kwargs=None,
        dataset_type='nusc',
        empty_label=13,
        use_localaggprob=False,
        use_localaggprob_fast=False,
        combine_geosem=False,
        **kwargs,
    ):
        super().__init__(init_cfg)
        
        self.num_classes = num_classes
        self.use_localaggprob = use_localaggprob
        if use_localaggprob:
            if use_localaggprob_fast:
                import local_aggregate_prob_fast
                self.aggregator = local_aggregate_prob_fast.LocalAggregator(**cuda_kwargs)
            else:
                import local_aggregate_prob
                self.aggregator = local_aggregate_prob.LocalAggregator(**cuda_kwargs)
        else:
            import local_aggregate
            self.aggregator = local_aggregate.LocalAggregator(**cuda_kwargs)
        
        self.combine_geosem = combine_geosem
        # B = empty_args['batch_size']
        if with_empty:
            self.empty_scalar = nn.Parameter(torch.ones(1, dtype=torch.float) * 10.0)
            self.register_buffer('empty_mean', torch.tensor(empty_args['mean'])[None, None, :])
            self.register_buffer('empty_scale', torch.tensor(empty_args['scale'])[None, None, :])
            self.register_buffer('empty_rot', torch.tensor([1., 0., 0., 0.])[None, None, :])
            self.register_buffer('empty_sem', torch.zeros(self.num_classes)[None, None, :])
            self.register_buffer('empty_opa', torch.ones(1)[None, None, :])
        self.with_emtpy = with_empty
        self.empty_args = empty_args
        self.dataset_type = dataset_type
        self.empty_label = empty_label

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
        self.register_buffer('zero_tensor', torch.zeros(1, dtype=torch.float))

    def init_weights(self):
        for m in self.modules():
            if hasattr(m, "init_weight"):
                m.init_weight()

    def _sampling(self, gt_xyz, gt_label, gt_mask=None):
        if gt_mask is None:
            gt_label = gt_label.flatten(1)
            gt_xyz = gt_xyz.flatten(1, 3)
        else:
            assert gt_label.shape[0] == 1, "OccLoss does not support bs > 1"
            gt_label = gt_label[gt_mask].reshape(1, -1)
            gt_xyz = gt_xyz[gt_mask].reshape(1, -1, 3)
        return gt_xyz, gt_label

    def prepare_gaussian_args(self, gaussians):
        means = gaussians.means # b, g, 3
        scales = gaussians.scales # b, g, 3
        rotations = gaussians.rotations # b, g, 4
        opacities = gaussians.semantics # b, g, c
        origi_opa = gaussians.opacities # b, g, 1
        B = means.shape[0]
        if origi_opa.numel() == 0:
            origi_opa = torch.ones_like(opacities[..., :1], requires_grad=False)
        if self.with_emtpy:
            assert opacities.shape[-1] == self.num_classes - 1
            if 'kitti' in self.dataset_type:
                opacities = torch.cat([torch.zeros_like(opacities[..., :1]), opacities], dim=-1)
            else:
                opacities = torch.cat([opacities, torch.zeros_like(opacities[..., :1])], dim=-1)
            means = torch.cat([means, self.empty_mean.expand(B, -1, -1)], dim=1)
            scales = torch.cat([scales, self.empty_scale.expand(B, -1, -1)], dim=1)
            rotations = torch.cat([rotations, self.empty_rot.expand(B, -1, -1)], dim=1)
            empty_sem = self.empty_sem.clone()
            empty_sem[..., self.empty_label] += self.empty_scalar
            opacities = torch.cat([opacities, empty_sem.expand(B, -1, -1)], dim=1)
            origi_opa = torch.cat([origi_opa, self.empty_opa.expand(B, -1, -1)], dim=1)
        elif self.use_localaggprob:
            assert opacities.shape[-1] == self.num_classes - 1
            opacities = opacities.softmax(dim=-1)
            if 'kitti' in self.dataset_type:
                opacities = torch.cat([torch.zeros_like(opacities[..., :1]), opacities], dim=-1)
            else:
                opacities = torch.cat([opacities, torch.zeros_like(opacities[..., :1])], dim=-1)

        bs, g, _ = means.shape
        S = torch.zeros(bs, g, 3, 3, dtype=means.dtype, device=means.device)
        S[..., 0, 0] = scales[..., 0]
        S[..., 1, 1] = scales[..., 1]
        S[..., 2, 2] = scales[..., 2]
        R = get_rotation_matrix(rotations) # b, g, 3, 3
        M = torch.matmul(S, R)
        Cov = torch.matmul(M.transpose(-1, -2), M)
        CovInv = Cov.cpu().inverse().cuda() # b, g, 3, 3
        return means, origi_opa, opacities, scales, CovInv

    def forward(
        self,
        scene_representations,
        scene_metas=None,
        **kwargs
    ):

        ms_prediction = []
        ms_bin_logits = []
        ms_density = []
        ms_sampled_label = []
        ms_sampled_xyz = []
        ms_occ_cam_mask = []
        ms_final_prediction = []
        if "is_fused" in scene_metas[0]:
            for s in range(len(scene_representations)):
                prediction = []
                bin_logits = []
                density = []
                occ_xyz = scene_metas[s]['voxel_xyz'].to(self.zero_tensor.device)
                occ_label = scene_metas[s]['voxel_labels'].to(self.zero_tensor.device)
                occ_cam_mask = scene_metas[s]['voxel_cam_mask'].to(self.zero_tensor.device)
                sampled_xyz, sampled_label = self._sampling(occ_xyz, occ_label, None)#展平
                ms_sampled_xyz.append(sampled_xyz)
                ms_sampled_label.append(sampled_label)
                ms_occ_cam_mask.append(occ_cam_mask)
                
                gaussians = scene_representations[s]
                means, origi_opa, opacities, scales, CovInv = self.prepare_gaussian_args(gaussians)
                bs, g = means.shape[:2]

                semantics = self.aggregator(
                    sampled_xyz.clone().float(), 
                    means, 
                    origi_opa.reshape(bs, g),
                    opacities,
                    scales,
                    CovInv) # CovInv: 协方差矩阵的逆
                if self.use_localaggprob:
                    if self.combine_geosem:
                        sem = semantics[0][:, :-1] * semantics[1].unsqueeze(-1)
                        geo = 1 - semantics[1].unsqueeze(-1)
                        geosem = torch.cat([sem, geo], dim=-1)
                    else:
                        geosem = semantics[0]
                        
                    prediction.append(geosem[None].transpose(1, 2))
                    bin_logits.append(semantics[1][None])
                    density.append(semantics[2][None])
                else:
                    prediction.append(semantics.transpose(1, 2))
                if self.use_localaggprob and not self.combine_geosem:
                    threshold = kwargs.get("sigmoid_thresh", 0.2)
                    final_semantics = prediction[-1].argmax(dim=1)
                    final_occupancy = bin_logits[-1] > threshold
                    final_prediction = torch.ones_like(final_semantics) * self.empty_label
                    final_prediction[final_occupancy] = final_semantics[final_occupancy]
                else:
                    final_prediction = prediction[-1].argmax(dim=1)
                ms_prediction.append(prediction)
                ms_bin_logits.append(bin_logits)
                ms_density.append(density)
                ms_final_prediction.append(final_prediction)

            ms_prediction_ts = torch.stack([x[0] for x in ms_prediction]).transpose(0, 1) #
            # ms_bin_logits_ts = torch.stack([x[0] for x in ms_bin_logits])
            # ms_density_ts = torch.stack([x[0] for x in ms_density])
            ms_sampled_label_ts = torch.stack([x[0] for x in ms_sampled_label])
            ms_sampled_xyz_ts = torch.stack([x[0] for x in ms_sampled_xyz])
            ms_occ_cam_mask_ts = torch.stack([x[0] for x in ms_occ_cam_mask])
            ms_final_prediction_ts = torch.stack([x[0] for x in ms_final_prediction])
        else:
            for s in range(len(scene_representations)):
                num_decoder = len(scene_representations[s])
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
                prediction = []
                bin_logits = []
                density = []
                occ_xyz = scene_metas[s]['voxel_xyz'].to(self.zero_tensor.device)
                occ_label = scene_metas[s]['voxel_labels'].to(self.zero_tensor.device)
                occ_cam_mask = scene_metas[s]['voxel_cam_mask'].to(self.zero_tensor.device)
                sampled_xyz, sampled_label = self._sampling(occ_xyz, occ_label, None)#展平
                ms_sampled_xyz.append(sampled_xyz)
                ms_sampled_label.append(sampled_label)
                ms_occ_cam_mask.append(occ_cam_mask)
                for idx in apply_loss_layers:
                    gaussians = scene_representations[s][idx]['gaussian']

                    means, origi_opa, opacities, scales, CovInv = self.prepare_gaussian_args(gaussians)
                    bs, g = means.shape[:2]

                    semantics = self.aggregator(
                        sampled_xyz.clone().float(), 
                        means, 
                        origi_opa.reshape(bs, g),
                        opacities,
                        scales,
                        CovInv) # CovInv: 协方差矩阵的逆
                    if self.use_localaggprob:
                        if self.combine_geosem:
                            sem = semantics[0][:, :-1] * semantics[1].unsqueeze(-1)
                            geo = 1 - semantics[1].unsqueeze(-1)
                            geosem = torch.cat([sem, geo], dim=-1)
                        else:
                            geosem = semantics[0]
                            
                        prediction.append(geosem[None].transpose(1, 2))
                        bin_logits.append(semantics[1][None])
                        density.append(semantics[2][None])
                    else:
                        prediction.append(semantics.transpose(1, 2))
                if self.use_localaggprob and not self.combine_geosem:
                    threshold = kwargs.get("sigmoid_thresh", 0.2)
                    final_semantics = prediction[-1].argmax(dim=1)
                    final_occupancy = bin_logits[-1] > threshold
                    final_prediction = torch.ones_like(final_semantics) * self.empty_label
                    final_prediction[final_occupancy] = final_semantics[final_occupancy]
                else:
                    final_prediction = prediction[-1].argmax(dim=1)
                ms_prediction.append(prediction)
                ms_bin_logits.append(bin_logits)
                ms_density.append(density)
                ms_final_prediction.append(final_prediction)

            ms_prediction_ts = torch.stack([x[0] for x in ms_prediction]).transpose(0, 1) #
            # ms_bin_logits_ts = torch.stack([x[0] for x in ms_bin_logits])
            # ms_density_ts = torch.stack([x[0] for x in ms_density])
            ms_sampled_label_ts = torch.stack([x[0] for x in ms_sampled_label])
            ms_sampled_xyz_ts = torch.stack([x[0] for x in ms_sampled_xyz])
            ms_occ_cam_mask_ts = torch.stack([x[0] for x in ms_occ_cam_mask])
            ms_final_prediction_ts = torch.stack([x[0] for x in ms_final_prediction])
        
        return {
            'ms_pred_occ': ms_prediction_ts,
            'ms_bin_logits': ms_bin_logits,
            'ms_density': ms_density,
            'ms_sampled_label': ms_sampled_label_ts,
            'ms_sampled_xyz': ms_sampled_xyz_ts,
            'ms_occ_mask': ms_occ_cam_mask_ts,
            'ms_final_occ': ms_final_prediction_ts,
            # 'gaussian': scene_representations[-1]['gaussian'],
            # 'gaussians': [r['gaussian'] for r in scene_representations]
        }
        

