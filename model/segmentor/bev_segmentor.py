
from mmseg.models import SEGMENTORS
from mmseg.models import build_backbone

from .base_segmentor import CustomBaseSegmentor
import torch, time
import numpy as np

from .renew_gaussian import renew_gaussian



@SEGMENTORS.register_module()
class BEVSegmentor(CustomBaseSegmentor):

    def __init__(
        self,
        freeze_img_backbone=False,
        freeze_img_neck=False,
        freeze_lifter=False,
        img_backbone_out_indices=[1, 2, 3],
        extra_img_backbone=None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        # self.fp16_enabled = False
        self.freeze_img_backbone = freeze_img_backbone
        self.freeze_img_neck = freeze_img_neck
        self.img_backbone_out_indices = img_backbone_out_indices
        # self.use_post_fusion = use_post_fusion

        if freeze_img_backbone:
            self.img_backbone.requires_grad_(False)
        if freeze_img_neck:
            self.img_neck.requires_grad_(False)
        if freeze_lifter:
            self.lifter.requires_grad_(False)
            if hasattr(self.lifter, "random_anchors"):
                self.lifter.random_anchors.requires_grad = True
        if extra_img_backbone is not None:
            self.extra_img_backbone = build_backbone(extra_img_backbone)

    

    def extract_img_feat(self, imgs, **kwargs):
        """Extract features of images."""
        result = {}

        B, N, C, H, W = imgs.size()
        imgs = imgs.reshape(B * N, C, H, W)
        img_feats_backbone = self.img_backbone(imgs)
        if isinstance(img_feats_backbone, dict):
            img_feats_backbone = list(img_feats_backbone.values())
        img_feats = []
        for idx in self.img_backbone_out_indices:
            img_feats.append(img_feats_backbone[idx])
        img_feats = self.img_neck(img_feats)
        if isinstance(img_feats, dict):
            secondfpn_out = img_feats["secondfpn_out"][0]
            BN, C, H, W = secondfpn_out.shape
            secondfpn_out = secondfpn_out.view(B, int(BN / B), C, H, W)
            img_feats = img_feats["fpn_out"]
            result.update({"secondfpn_out": secondfpn_out})

        img_feats_reshaped = []
        for img_feat in img_feats:
            BN, C, H, W = img_feat.size()
            # if self.use_post_fusion:
            #     img_feats_reshaped.append(img_feat.unsqueeze(1))
            # else:
            img_feats_reshaped.append(img_feat.view(B, int(BN / B), C, H, W))
        result.update({'ms_img_feats': img_feats_reshaped})
        return result
    

    
    def forward_extra_img_backbone(self, imgs, **kwargs):
        """Extract features of images."""
        B, N, C, H, W = imgs.size()
        imgs = imgs.reshape(B * N, C, H, W)
        img_feats_backbone = self.extra_img_backbone(imgs)

        if isinstance(img_feats_backbone, dict):
            img_feats_backbone = list(img_feats_backbone.values())

        img_feats_backbone_reshaped = []
        for img_feat_backbone in img_feats_backbone:
            BN, C, H, W = img_feat_backbone.size()
            img_feats_backbone_reshaped.append(
                img_feat_backbone.view(B, int(BN / B), C, H, W))
        return img_feats_backbone_reshaped
    def get_meshgrid(self, ranges, grid, reso):
        xxx = torch.arange(grid[0], dtype=torch.float) * reso + 0.5 * reso + ranges[0]
        yyy = torch.arange(grid[1], dtype=torch.float) * reso + 0.5 * reso + ranges[1]
        zzz = torch.arange(grid[2], dtype=torch.float) * reso + 0.5 * reso + ranges[2]

        xxx = xxx[:, None, None].expand(*grid)
        yyy = yyy[None, :, None].expand(*grid)
        zzz = zzz[None, None, :].expand(*grid)

        xyz = torch.stack([
            xxx, yyy, zzz
        ], dim=-1).numpy()
        return xyz # x, y, z, 3

    def forward(self,
                metas=None,
                all_cav_imgs=None,
                points=None,
                occ_only=False,
                rep_only=False,
                extra_backbone=False,
                **kwargs,
        ):
        """Forward training function.
        """
        #额外backbone和neck
        if extra_backbone:
            return self.forward_extra_img_backbone(imgs=all_cav_imgs)    
        results = {
            'imgs': all_cav_imgs,
            'metas': metas,
            'points': points
        }

        results.update(kwargs)
        outs = self.extract_img_feat(**results)#backbone+ neck
        results.update(outs)

        # torch.cuda.synchronize()
        # start_time = time.perf_counter()
        outs = self.lifter(**results)

        # torch.cuda.synchronize()
        # elapsed = time.perf_counter() - start_time
        # results.update({"lifter_time": elapsed})
        results.update(outs)
        outs = self.encoder(**results)
        if rep_only:
            return outs['representation']
        results.update(outs)
        
        # from visualizition.vis import save_gaussian_minimal
        # gs=results['representation'][3]['gaussian']
        # save_gaussian_minimal(
        #     path="./visualization",
        #     G=gs,
        #     name="fusion_gaussian",
        #     roi={"x":(-20,20),"y":(-20,20),"z":(-2.3,0.9)},
        #     opacity_thresh=0.02,
        #     max_gs=60000
        # )

        # single train时不使用fusion module
        if metas["single_train"]:
            results.update(renew_gaussian(metas, results['representation']))
            if occ_only and hasattr(self.head, "forward_occ"):
                outs = self.head.forward_occ(**results)
            else:
                outs = self.head(**results)  
                results.update(outs)
            return results
        else:
            outs = self.fusion_module(**results)

            results.update(outs)
            if occ_only and hasattr(self.head, "forward_occ"):
                outs = self.head.forward_occ(**results)
            else:
                outs = self.head(**results)  
                results.update(outs)
 
            return results