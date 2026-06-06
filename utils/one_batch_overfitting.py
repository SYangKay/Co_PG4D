import os, os.path as osp, numpy as np

import warnings

warnings.filterwarnings("ignore")

import torch

from utils.train_util import info_to_device
from config.label_config.opv2v_label_mapping import opv2v_label_mapping_dict
from visualizition.vis import save_occ_minimal


def one_batch_overfitting(
    my_model,
    train_dataset_loader,
    cfg,
    args,
    amp,
    loss_func,
    local_rank,
    print_freq,
    logger,
):
    ## 单batch过拟合测试
    my_model.train()
    os.environ["eval"] = "false"
    torch.backends.cudnn.benchmark = False
    print("[DEBUG] Start single-batch overfit test ...")
    data = next(iter(train_dataset_loader))
    for k in list(data.keys()):
        if isinstance(data[k], torch.Tensor):
            data[k] = data[k].cuda()

    all_cav_imgs = data["all_cav_imgs"]
    metas = {}
    metas["cav_pos"] = data["cavs_pos"]
    metas["img_shapes"] = data["img_shapes"]
    metas["projection_mat"] = data["projection_mat"]
    metas["voxel_xyz"] = data["voxel_xyz"]
    metas["voxel_cam_mask"] = data["voxel_cam_mask"]
    metas["voxel_labels"] = data["co_label2stack"]
    metas["batch_id_list"] = data["batch_id_list"]
    metas["cavs_ids_list"] = data["cavs_ids_list"]

    dbg_opt = torch.optim.AdamW(my_model.parameters(), lr=1e-3)
    best = float("inf")
    for i in range(500):
        dbg_opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(amp):
            result_dict = my_model(
                all_cav_imgs=all_cav_imgs,
                metas=metas,
            )
            
            # 统计各类比例
            if local_rank == 0 and i % print_freq == 0:
                with torch.no_grad():
                    num_classes = cfg.nbr_class
                    label_hist = torch.bincount(
                        metas["voxel_labels"].flatten(), minlength=num_classes
                    ).float()
                    pred_hist = torch.bincount(
                        result_dict["ms_final_occ"].flatten(), minlength=num_classes
                    ).float()
                    label_ratio = (label_hist / label_hist.sum()).cpu().numpy()
                    pred_ratio = (pred_hist / pred_hist.sum()).cpu().numpy()
                    logger.info(f"[CLASS] label ratio: {label_ratio}")
                    logger.info(f"[CLASS] pred  ratio: {pred_ratio}")
            
            loss_input = {"metas": data, "global_iter": i}
            for loss_input_key, loss_input_val in cfg.loss_input_convertion.items():
                loss_input.update({loss_input_key: result_dict[loss_input_val]})
            loss, loss_dict = loss_func(loss_input)
        if amp:
            scaler = torch.cuda.amp.GradScaler()
            scaler.scale(loss).backward()
            scaler.step(dbg_opt)
            scaler.update()
        else:
            loss.backward()
            dbg_opt.step()
        if loss.item() < best:
            best = loss.item()
        if i % 10 == 0:
            print(f"Iter {i}, loss: {loss.item()}, best: {best}")
    print("[DEBUG] Single-batch overfit test done, exit now.")
    pred_occ = result_dict["ms_final_occ"][0]

    save_dir = osp.join(args.work_dir, "val_vis")
    os.makedirs(save_dir, exist_ok=True)
    occ_shape = [100, 100, 8]

    save_occ_minimal(save_dir, pred_occ.reshape(*occ_shape), f"val_SBT_pred")
    return
