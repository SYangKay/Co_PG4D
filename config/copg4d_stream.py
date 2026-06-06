_base_ = ["./_base_/misc.py", "./_base_/model.py", "./_base_/surroundocc.py"]

single_train = False # single or collaborative
batch_size = 1
amp = False
grid_resolution = 0.4

single_vox_range = [-20, -20, -2.3, 20, 20, 0.9]
single_h = 100
single_w = 100
single_z = 8
single_grid_size = [single_h, single_w, single_z]


co_vox_range = [-20, -20, -2.3, 20, 20, 0.9]
co_h=100
co_w=100
co_z=8
co_grid_size = [co_h, co_w, co_z]
single_trian_result="/home/yang/CoGaussian/cogaussian_opv2v/out/cgs_sc_0116/epoch_30.pth"


empty_label = 13
nbr_class = 14
max_epochs = 40
num_workers_dataloader = 8

opacity_thresh = 0

# num_heads = 8
# encoder_layers = 5
# decoder_layer = 1
# time_decoder_layer = 2

##############dataset##############
single_max_volume_space = single_vox_range[3:]
single_min_volume_space = single_vox_range[:3]
co_max_volume_space = co_vox_range[3:]
co_min_volume_space = co_vox_range[:3]

dataset_params = dict(
    ignore_label=-99, label_mapping="./config/label_config/opv2v_label_name.yaml"
)

train_data_loader = dict(
    root_dir="/home/yang/CoGaussian/cogaussian_opv2v/opv2v_dataset/OPV2V/train",
    fill_label=empty_label,
    grid_resolution=grid_resolution,

    single_grid_size=single_grid_size,
    single_voxel_range=single_vox_range,
    single_max_volume_space=single_max_volume_space,
    single_min_volume_space=single_min_volume_space,

    co_grid_size=co_grid_size,
    co_voxel_range=co_vox_range,
    co_max_volume_space=co_max_volume_space,
    co_min_volume_space=co_min_volume_space,

    scale_rate=1,  # 数据集等比缩放倍率
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers_dataloader,
    single_train=single_train,
)

val_data_loader = dict(
    validate_dir="/home/yang/CoGaussian/cogaussian_opv2v/opv2v_dataset/OPV2V/validate",
    fill_label=empty_label,
    grid_resolution=grid_resolution,

    single_grid_size=single_grid_size,
    single_voxel_range=single_vox_range,
    single_max_volume_space=single_max_volume_space,
    single_min_volume_space=single_min_volume_space,

    co_grid_size=co_grid_size,
    co_voxel_range=co_vox_range,
    co_max_volume_space=co_max_volume_space,
    co_min_volume_space=co_min_volume_space,

    scale_rate=1,  # 数据集等比缩放倍率
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers_dataloader,
    single_train=single_train,
)

unique_label = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]


#############optimizer#############

optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(
        type="AdamW",
        lr=2e-5,
        weight_decay=0.01,
    ),
    paramwise_cfg=dict(
        custom_keys={
            "img_backbone": dict(lr_mult=0.1),
        }
    ),
    # 梯度裁剪，可选
    clip_grad=dict(max_norm=35, norm_type=2),
    # accumulative_counts=task_config["gradient_accumulate_steps"],
)
grad_max_norm = 35


############## config_models ##############

# ========= model config(gformer) ===============
loss = dict(
    type="MultiLoss",
    loss_cfgs=[
        dict(
            type="OccupancyLoss",
            weight=1.0,
            empty_label=empty_label,
            num_classes=nbr_class,
            use_focal_loss=False,
            use_dice_loss=False,
            balance_cls_weight=True,
            multi_loss_weights=dict(
                loss_voxel_ce_weight=10.0, loss_voxel_lovasz_weight=1.0
            ),
            use_sem_geo_scal_loss=False,
            use_lovasz_loss=True,
            lovasz_ignore=empty_label,
            # manual_class_weight=[
            #     1.01552756, 1.06897009, 1.30013094, 1.07253735, 0.94637502, 1.10087012,
            #     1.26960524, 1.06258364, 1.189019,   1.06217292, 1.00595144, 0.85706115,
            #     1.03923299, 0.90867526, 0.8936431,  0.85486129, 0.8527829,  0.5       ]
            # manual_class_weight=[
            #     0.5,
            #     1.0,
            #     1.0,
            #     1.0,
            #     1.0,
            #     1.0,
            #     1.0,
            #     1.0,
            #     1.0,
            #     1.0,
            #     1.0,
            #     1.0,
            #     1.0,
            # ],
            manual_class_weight=[
                0.9622,
                1.0117,
                1.0253,
                0.8993,
                1.1496,
                0.8413,
                0.9092,
                0.9600,
                0.9374,
                1.0025,
                1.0226,
                1.4045,
                1.3744,
                0.5,
            ],
            # manual_class_weight=[
            #     0.6,
            #     1.32,
            #     0.77,
            #     1.32,
            #     0.26,
            #     0.28,
            #     1.32,
            #     0.96,
            #     1.32,
            #     1.32,
            #     1.32,
            #     1.32,
            #     1.32,
            #     0.2,
            # ],
            ignore_empty=False,
            lovasz_use_softmax=False,
        ),
        dict(type="PixelDistributionLoss", weight=1.0, use_sigmoid=False),
    ],
)

loss_input_convertion = dict(
    pred_occ="ms_pred_occ",
    sampled_xyz="ms_sampled_xyz",
    sampled_label="ms_sampled_label",
    occ_mask="ms_occ_mask",
    bin_logits="ms_bin_logits",
    density="ms_density",
    pixel_logits="pixel_logits",
    pixel_gt="pixel_gt",
    loss_voxel_mask="loss_voxel_mask",
)


# ========= model config ===============
num_levels = 4
num_groups = 4
use_deformable_func = True

embed_dims = 128
num_decoder = 4
num_single_frame_decoder = 1
# pc_range = [-20.0, -20.0, -2.4, 20.0, 20.0, 0.8]
pc_range = single_vox_range
voxel_size = grid_resolution
scale_range = [0.08, 0.64]
empty_label = empty_label
xyz_coordinate = "cartesian"
phi_activation = "sigmoid"
include_opa = True
load_from = "ckpts/r101_dcn_fcos3d_pretrain.pth"

semantics = True
semantic_dim = nbr_class - 1

model = dict(
    type="BEVSegmentor",
    freeze_lifter=True,
    img_backbone_out_indices=[0, 1, 2, 3],
    img_backbone=dict(
        _delete_=True,
        type="ResNet",
        depth=101,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type="BN2d", requires_grad=False),
        norm_eval=True,
        style="caffe",
        with_cp=True,
        dcn=dict(
            type="DCNv2", deform_groups=1, fallback_on_stride=False
        ),  # original DCNv2 will print log when perform load_state_dict
        stage_with_dcn=(False, False, True, True),
    ),
    img_neck=dict(
        type="FPN",
        num_outs=num_levels,
        start_level=1,
        out_channels=embed_dims,
        add_extra_convs="on_output",
        relu_before_extra_convs=True,
        in_channels=[256, 512, 1024, 2048],
    ),
    lifter=dict(
        type="GaussianLifterV2",
        num_anchor=3200,
        embed_dims=embed_dims,
        anchor_grad=False,
        feat_grad=False,
        phi_activation=phi_activation,
        semantics=semantics,
        semantic_dim=semantic_dim,
        include_opa=include_opa,
        num_samples=128,
        anchors_per_pixel=1,
        random_sampling=False,
        projection_in=None,
        pc_range=pc_range,
        voxel_size=voxel_size,
        occ_resolution=[single_h, single_w, single_z],
        empty_label=empty_label,
        anchor_per_picxel=1,
        initializer=dict(
            type="ResNetSecondFPN",
            img_backbone_out_indices=[0, 1, 2, 3],
            img_backbone_config=dict(
                type="ResNet",
                depth=101,
                num_stages=4,
                out_indices=(0, 1, 2, 3),
                frozen_stages=1,
                norm_cfg=dict(type="BN2d", requires_grad=False),
                norm_eval=True,
                style="caffe",
                with_cp=True,
                dcn=dict(
                    type="DCNv2", deform_groups=1, fallback_on_stride=False
                ),  # original DCNv2 will print log when perform load_state_dict
                stage_with_dcn=(False, False, True, True),
            ),
            neck_confifg=dict(
                type="SECONDFPN",
                in_channels=[256, 512, 1024, 2048],
                out_channels=[embed_dims] * 4,
                upsample_strides=[0.5, 1, 2, 4],
            ),
        ),
        initializer_img_downsample=None,
        pretrained_path="./ckpts/gfv2_lifter_pretrain.pth",
        deterministic=False,
        random_samples=3200,
    ),
    encoder=dict(
        type="GaussianOccEncoder",
        anchor_encoder=dict(
            type="SparseGaussian3DEncoder",
            embed_dims=embed_dims,
            include_opa=include_opa,
            semantics=semantics,
            semantic_dim=semantic_dim,
        ),
        norm_layer=dict(type="LN", normalized_shape=embed_dims),
        ffn=dict(
            type="AsymmetricFFN",
            in_channels=embed_dims,
            embed_dims=embed_dims,
            feedforward_channels=embed_dims * 4,
            ffn_drop=0.1,
            add_identity=False,
        ),
        deformable_model=dict(
            type='DeformableFeatureAggregation',
            embed_dims=embed_dims,
            num_groups=num_groups,
            num_levels=num_levels,
            num_cams=4,
            attn_drop=0.15,
            use_deformable_func=use_deformable_func,
            use_camera_embed=True,
            residual_mode="none",
            kps_generator=dict(
                type="SparseGaussian3DKeyPointsGenerator",
                embed_dims=embed_dims,
                phi_activation=phi_activation,
                xyz_coordinate=xyz_coordinate,
                num_learnable_pts=6,
                fix_scale=[
                    [0, 0, 0],
                    [0.45, 0, 0],
                    [-0.45, 0, 0],
                    [0, 0.45, 0],
                    [0, -0.45, 0],
                    [0, 0, 0.45],
                    [0, 0, -0.45],
                ],
                pc_range=pc_range,
                scale_range=scale_range,
                learnable_fixed_scale=6.0,
            ),
        ),
        refine_layer=dict(
            type="SparseGaussian3DRefinementModuleV2",
            embed_dims=embed_dims,
            pc_range=pc_range,
            scale_range=scale_range,
            restrict_xyz=False,
            unit_xyz=[4.0, 4.0, 1.0],
            refine_manual=None,
            phi_activation=phi_activation,

            semantics=semantics,
            semantic_dim=semantic_dim,
            include_opa=include_opa,
            xyz_coordinate=xyz_coordinate,
            semantics_activation="identity",
        ),
        spconv_layer=dict(
            _delete_=True,
            type="SparseConv3D",
            in_channels=embed_dims,
            embed_channels=embed_dims,
            pc_range=pc_range,
            grid_size=[grid_resolution, grid_resolution, grid_resolution],
            phi_activation=phi_activation,
            xyz_coordinate=xyz_coordinate,
            use_out_proj=True,
            use_multi_layer=True,
        ),
        num_decoder=num_decoder,
        num_single_frame_decoder=num_single_frame_decoder,
        operation_order=[
            "identity",
            "deformable",
            "add",
            "norm",

            "identity",
            "ffn",
            "add",
            "norm",

            "identity",
            "spconv",
            "add",
            "norm",

            "identity",
            "ffn",
            "add",
            "norm",

            "refine",
        ]
        * num_decoder,
    ),
    fusion_module=dict(
        type="GaussianFusion",
        scene_id_key="batch_id_list",
        voxel_xyz_key="voxel_xyz",
        voxel_label_key="voxel_labels",
        voxel_mask_key="voxel_cam_mask",
        apply_loss_type="random_1",
        spconv_in_channels=64,
        spconv_embed_channels=64,
        spconv_kernel_size=5,

        single_grid_size=single_grid_size,
        co_grid_size=co_grid_size,
        single_voxel_range=single_vox_range,
        co_voxel_range=co_vox_range,
        grid_resolution=grid_resolution,
        liner_lifting_in_dim=29,
        liner_lifting_out_dim=64,
        refine_head_out_dim=23,

        opacity_thresh = opacity_thresh
    ),
    head=dict(
        type="GaussianHead",
        apply_loss_type="random_1",
        num_classes=semantic_dim + 1,
        empty_label=empty_label,
        single_empty_args=dict(
            _delete_=True,
            mean=[0, 0, -1.0],
            scale=[100, 100, 8.0],
        ),
        co_empty_args=dict(
            _delete_=True,
            mean=[0, 0, -1.0],
            scale=[100, 100, 8.0],
        ),
        with_empty=False,
        use_localaggprob=True,
        use_localaggprob_fast=False,
        combine_geosem=True,
        single_cuda_kwargs=dict(
            # _delete_=True,
            scale_multiplier=4,
            H=single_h,
            W=single_w,
            D=single_z,
            pc_min = single_vox_range[:3],
            grid_size=grid_resolution,
        ),
        co_cuda_kwargs=dict(
            # _delete_=True,
            scale_multiplier=4,
            H=co_h,
            W=co_w,
            D=co_z,
            pc_min = co_vox_range[:3],
            grid_size=grid_resolution,
        ),
    ),
)
