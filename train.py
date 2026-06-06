import os, time, argparse, os.path as osp, numpy as np

import warnings

warnings.filterwarnings("ignore")

import torch
import torch.distributed as dist

from mmengine.optim import build_optim_wrapper
from mmseg.models import build_segmentor

from timm.scheduler import CosineLRScheduler, MultiStepLRScheduler

import model
from opv2v_dataset.opv2v_dataset import get_opv2v_label_name
from builder import copg4d_opv2v_databuilder

# from utils.one_batch_overfitting import one_batch_overfitting
from utils.env_setting import global_setting

from loss import OPENOCC_LOSS

def grad_norm_val(params):
    return torch.norm(torch.cat([
        p.grad.flatten() for p in params if p.grad is not None
    ]))


def main(local_rank, args):

    # global setting
    cfg, use_ddp, writer, world_size, logger = global_setting(
        args,
        local_rank,
    )

    # dataset and dataloader
    dataset_config = cfg.dataset_params
    train_dataloader_config = cfg.train_data_loader
    val_dataloader_config = cfg.val_data_loader
    opv2v_label_name = get_opv2v_label_name(dataset_config["label_mapping"])
    unique_label = np.asarray(cfg.unique_label)
    unique_label_str = [opv2v_label_name[x] for x in unique_label]

    train_dataset_loader, val_dataset_loader = copg4d_opv2v_databuilder.build(
        train_dataloader_config, val_dataloader_config, dist=dist
    )
    print("now dataloader has been built")

    # build model
    my_model = build_segmentor(cfg.model)
    my_model.init_weights()
    n_parameters = sum(p.numel() for p in my_model.parameters() if p.requires_grad)
    logger.info(f'Number of params: {n_parameters}')
    # logger.info(f'Params require grad: {[n for n, p in my_model.named_parameters() if p.requires_grad]}')
    my_model = my_model.cuda()
    if args.gpus > 1:
        print("done build model, now ddp model")
        if cfg.get("syncBN", True):
            my_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(my_model)
            logger.info("converted sync bn.")

        find_unused_parameters = cfg.get("find_unused_parameters", True)
        ddp_model_module = torch.nn.parallel.DistributedDataParallel
        my_model = ddp_model_module(
            my_model,
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
            find_unused_parameters=find_unused_parameters,
        )
        raw_model = my_model.module
        logger.info("done ddp model")
    else:
        raw_model = my_model
        logger.info("done single gpu model")
    

    # optimizer,scheduler,loss function, trainning settings
    optimizer = build_optim_wrapper(my_model, cfg.optim_wrapper)
    loss_func = OPENOCC_LOSS.build(cfg.loss).cuda()
    max_num_epochs = cfg.max_epochs
    if cfg.get("multisteplr", False):
        scheduler = MultiStepLRScheduler(optimizer, **cfg.multisteplr_config)
    else:
        scheduler = CosineLRScheduler(
            optimizer,
            # t_initial=len(train_dataset_loader) * max_num_epochs / 2,
            t_initial=len(train_dataset_loader) * max_num_epochs,
            lr_min=cfg.optim_wrapper["optimizer"]["lr"]
            * cfg.get("min_lr_ratio", 0.1),
            warmup_t=cfg.get("warmup_iters", len(train_dataset_loader) / 5),
            warmup_lr_init=1e-6,
            t_in_epochs=False,
            # cycle_mul=1.0,
            # cycle_limit=3,
            # cycle_decay=1.0,
        )
    amp = cfg.get("amp", False)
    if amp:
        scaler = torch.cuda.amp.GradScaler()
        os.environ["amp"] = "true"
    else:
        os.environ["amp"] = "false"


    epoch = 0
    global_iter = 0
    last_iter = 0
    
    #resume and load
    cfg.resume_from = ""
    if osp.exists(osp.join(args.work_dir, "latest.pth")):
        cfg.resume_from = osp.join(args.work_dir, "latest.pth")
    if args.resume_from:
        cfg.resume_from = args.resume_from
    logger.info("resume from: " + cfg.resume_from)
    logger.info("work dir: " + args.work_dir)
    
    if cfg.resume_from and osp.exists(cfg.resume_from):
        map_location = "cpu"
        ckpt = torch.load(cfg.resume_from, map_location=map_location)
        print(raw_model.load_state_dict(ckpt["state_dict"], strict=False))
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        epoch = ckpt["epoch"]
        global_iter = ckpt["global_iter"]
        last_iter = ckpt["last_iter"] if "last_iter" in ckpt else 0
        if hasattr(train_dataset_loader.sampler, "set_last_iter"):
            train_dataset_loader.sampler.set_last_iter(last_iter)
        print(f"successfully resumed from epoch {epoch}")
    elif cfg.load_from:
        ckpt = torch.load(cfg.load_from, map_location="cpu")
        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
        try:
            print(raw_model.load_state_dict(state_dict, strict=False))
        except:
            from misc.checkpoint_util import refine_load_from_sd

            # refine_load_from_sd对state_dict的key做一些清理（比如去掉 'module.' 前缀、重命名层、过滤掉无用参数）
            print(
                raw_model.load_state_dict(refine_load_from_sd(state_dict), strict=False)
            )
    
    print("Trainable params:")
    print([n for n,p in my_model.named_parameters() if p.requires_grad])


    # trianing

    # trianing settings
    print_freq = cfg.print_freq
    first_run = True
    grad_accumulation = args.gradient_accumulation
    grad_norm = 0
    from misc.metric_util import MeanIoU

    miou_metric = MeanIoU(
        list(range(0, cfg['nbr_class']-1)), cfg['empty_label'], unique_label_str, True, cfg['empty_label'], filter_minmax=False
    )
    miou_metric.reset()

    # start training
    # my_model._set_static_graph() #多卡训练时此句打开
    while epoch < max_num_epochs:
        my_model.train()
        os.environ["eval"] = "false"
        set_epoch=hasattr(train_dataset_loader.sampler, "set_epoch")
        logger.info(f"dose dataloader have set_epoch? {set_epoch}")
        if set_epoch:
            train_dataset_loader.sampler.set_epoch(epoch)
        loss_list = []
        # time.sleep(10)
        data_time_s = time.time()
        time_s = time.time()

        # each iteration
        for i_iter, data in enumerate(train_dataset_loader):

            # def sync(tag):
            #     torch.cuda.synchronize()
            #     if local_rank == 0:
            #         print(tag, flush=True)
            if first_run:
                i_iter = i_iter + last_iter

            for k in list(data.keys()):
                if isinstance(data[k], torch.Tensor):
                    data[k] = data[k].cuda()

            all_cav_imgs = data["all_cav_imgs"]
            metas = {}
            metas["cav_pos"] = data["cavs_pos"]
            metas["img_shapes"] = data["img_shapes"]
            metas['img_shapes'] = metas['img_shapes'][..., [1, 0, 2]]
            metas["projection_mat"] = data["projection_mat"]
            metas["voxel_xyz"] = data["voxel_xyz"]
            metas["voxel_cam_mask"] = data["voxel_cam_mask"]
            metas["voxel_labels"] = data["voxel_label"]
            metas["batch_id_list"] = data["batch_id_list"]
            metas["cavs_ids_list"] = data["cavs_ids_list"]
            metas["single_train"] = cfg.get("single_train", False)
            metas["ego_to_cav_projection"] = data["ego_to_cav_projection"]

            data_time_e = time.time()
            with torch.cuda.amp.autocast(
                amp
            ):  
                result_dict = my_model(
                    all_cav_imgs=all_cav_imgs,
                    metas=metas,
                )
                # 统计各类比例
                # if local_rank == 0 and i_iter % print_freq == 0:
                #     with torch.no_grad():
                #         num_classes = cfg.nbr_class
                #         label_hist = torch.bincount(
                #             metas["voxel_labels"].flatten(), minlength=num_classes
                #         ).float()
                #         pred_hist = torch.bincount(
                #             result_dict["ms_final_occ"].flatten(), minlength=num_classes
                #         ).float()
                #         label_ratio = (label_hist / label_hist.sum()).cpu().numpy()
                #         pred_ratio = (pred_hist / pred_hist.sum()).cpu().numpy()
                #         logger.info(f"[CLASS] label ratio: {label_ratio}")
                #         logger.info(f"[CLASS] pred  ratio: {pred_ratio}")

# 可视化
# from vis import save_occ_minimal
# pred_occ=result_dict['ms_final_occ'][0]
# save_dir=osp.join(args.work_dir, 'val_vis_pre')
# os.makedirs(save_dir, exist_ok=True)
# occ_shape = [100, 100, 8]
# save_occ_minimal(
#     save_dir,
#     pred_occ.reshape(*occ_shape),
#     f'val_SBT_pred')
# pred_occ=metas["voxel_labels"][0].flatten()
# save_dir=osp.join(args.work_dir, 'val_vis_gt')
# os.makedirs(save_dir, exist_ok=True)
# occ_shape = [100, 100, 8]
# save_occ_minimal(
#     save_dir,
#     pred_occ.reshape(*occ_shape),
#     f'val_SBT_pred')
# from vis import save_gaussian_minimal
# gs=result_dict['scene_representations'][0]
# save_gaussian_minimal(
#     path="./vis",
#     G=gs,
#     name="fusion_gaussian_scene",
#     roi={"x":(-20,20),"y":(-20,20),"z":(-2.3,0.9)},
#     opacity_thresh=0.02,
#     max_gs=60000
# )

                loss_input = {"metas": data, "global_iter": global_iter}
                for loss_input_key, loss_input_val in cfg.loss_input_convertion.items():
                    loss_input.update({loss_input_key: result_dict[loss_input_val]})
                # sync("S3 before loss")
                loss, loss_dict = loss_func(loss_input)
                # sync("S4 after loss")
                loss = loss / grad_accumulation

            # p = next(p for p in raw_model.parameters() if p.requires_grad)
            # print("dummy param:", p.shape, p.requires_grad)
            # loss = p.sum() * 0.0

            
            # 反向传播，更新权重
            if not amp:
                # sync("S5 before backward")

                with torch.autograd.detect_anomaly():
                    loss.backward()
                # sync("S6 after backward")
                if (global_iter + 1) % grad_accumulation == 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        my_model.parameters(), cfg.grad_max_norm
                    )
                    print(f"grad_norm: {grad_norm_val(my_model.parameters())}")
                    optimizer.step()
                    optimizer.zero_grad()
            else:
                scaler.scale(loss).backward()
                if (global_iter + 1) % grad_accumulation == 0:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        my_model.parameters(), cfg.grad_max_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

            loss_list.append(loss.detach().cpu().item())
            scheduler.step_update(global_iter)
            time_e = time.time()

            global_iter += 1
            if i_iter % print_freq == 0 and local_rank == 0:
                lr = max([p["lr"] for p in optimizer.param_groups])
                # lr = optimizer.param_groups[0]['lr']
                logger.info(
                    "[TRAIN] Epoch %d Iter %5d/%d: Loss: %.3f (%.3f), grad_norm: %.3f, lr: %.7f, time: %.3f (%.3f)"
                    % (
                        epoch,
                        i_iter,
                        len(train_dataset_loader),
                        loss.item(),
                        np.mean(loss_list),
                        grad_norm,
                        lr,
                        time_e - time_s,
                        data_time_e - data_time_s,
                    )
                )
                detailed_loss = []
                for loss_name, loss_value in loss_dict.items():
                    detailed_loss.append(f"{loss_name}: {loss_value:.5f}")
                detailed_loss = ", ".join(detailed_loss)
                logger.info(detailed_loss)
                loss_list = []
            data_time_s = time.time()
            time_s = time.time()
            if args.iter_resume:
                if (i_iter + 1) % 50 == 0 and local_rank == 0:
                    dict_to_save = {
                        "state_dict": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "epoch": epoch,
                        "global_iter": global_iter,
                        "last_iter": i_iter + 1,
                    }
                    save_file_name = os.path.join(
                        os.path.abspath(args.work_dir), "iter.pth"
                    )
                    torch.save(dict_to_save, save_file_name)
                    dst_file = osp.join(args.work_dir, "latest.pth")
                    # symlink(save_file_name, dst_file)
                    # logger.info(f'iter ckpt {i_iter + 1} saved!')
                    if not dist.is_initialized() or dist.get_rank() == 0:
                        if os.path.islink(dst_file) or os.path.exists(dst_file):
                            try:
                                os.remove(dst_file)
                            except FileNotFoundError:
                                pass
                        os.symlink(save_file_name, dst_file)

                    # 所有 rank 等待 rank0 完成操作
                    if dist.is_initialized():
                        dist.barrier()
                    logger.info(f"iter ckpt {i_iter + 1} saved!")

            # # 早点结束，调试用
            # if i_iter == 10:
            #     break

        # save checkpoint
        if local_rank == 0:
            dict_to_save = {
                "state_dict": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "global_iter": global_iter,
            }
            if cfg["single_train"]:
                save_file_name = os.path.join(
                    os.path.abspath(args.work_dir), f"epoch_{epoch+1}.pth"
                )
                torch.save(dict_to_save, save_file_name)
                dst_file = osp.join(args.work_dir, "latest.pth")
            else:
                save_file_name = os.path.join(
                    os.path.abspath(args.work_dir), f"epoch_fusion_{epoch+1}.pth"
                )
                torch.save(dict_to_save, save_file_name)
                dst_file = osp.join(args.work_dir, "fusion_latest.pth")
            
            # 单卡训练时打开注释
            if os.path.islink(dst_file) or os.path.exists(dst_file):
                try:
                    os.remove(dst_file)
                except FileNotFoundError:
                    pass
            os.symlink(save_file_name, dst_file)

            # 分布训练时打开注释:只有 rank0 创建或修改软链接
            # if not dist.is_initialized() or dist.get_rank() == 0:
            #     if os.path.islink(dst_file) or os.path.exists(dst_file):
            #         try:
            #             os.remove(dst_file)
            #         except FileNotFoundError:
            #             pass
            #     os.symlink(save_file_name, dst_file)

            # 所有 rank 等待 rank0 完成操作
            if dist.is_initialized():
                dist.barrier()

        epoch += 1
        first_run = False

        # eval
        if epoch % cfg.get("eval_every_epochs", 1) != 0:
            continue
        my_model.eval()
        os.environ["eval"] = "true"
        val_loss_list = []

        with torch.no_grad():
            for i_iter_val, data in enumerate(val_dataset_loader):

                for k in list(data.keys()):
                    if isinstance(data[k], torch.Tensor):
                        data[k] = data[k].cuda()

                all_cav_imgs = data["all_cav_imgs"]
                metas = {}
                metas["cav_pos"] = data["cavs_pos"]
                metas["img_shapes"] = data["img_shapes"]
                metas['img_shapes'] = metas['img_shapes'][..., [1, 0, 2]]
                metas["projection_mat"] = data["projection_mat"]
                metas["voxel_xyz"] = data["voxel_xyz"]
                metas["voxel_cam_mask"] = data["voxel_cam_mask"]
                metas["voxel_labels"] = data["voxel_label"]
                metas["batch_id_list"] = data["batch_id_list"]
                metas["cavs_ids_list"] = data["cavs_ids_list"]
                metas["single_train"] = cfg.get("single_train", False)
                metas["ego_to_cav_projection"] = data["ego_to_cav_projection"]

                data_time_e = time.time()
                with torch.cuda.amp.autocast(
                    amp
                ):  # amp:自动混合精度（Automatic Mixed Precision）
                    # forward + backward + optimize

                    # 前向传播
                    # result_dict = my_model(imgs=all_cav_imgs, metas=data, global_iter=global_iter)
                    # result_dict = my_model(
                    #     ego_imgs=data['ego_imgs'],
                    #     points=None,
                    #     input_data_dicts=input_data_dicts,
                    #     voxel_labels=voxel_labels,
                    # )

                    result_dict = my_model(
                        all_cav_imgs=all_cav_imgs,
                        metas=metas,
                    )
                    # 统计空类比例
                    if local_rank == 0 and i_iter % print_freq == 0:
                        with torch.no_grad():
                            num_classes = cfg.nbr_class
                            label_hist = torch.bincount(
                                metas["voxel_labels"].flatten(), minlength=num_classes
                            ).float()
                            pred_hist = torch.bincount(
                                result_dict["ms_final_occ"].flatten(),
                                minlength=num_classes,
                            ).float()
                            label_ratio = (label_hist / label_hist.sum()).cpu().numpy()
                            pred_ratio = (pred_hist / pred_hist.sum()).cpu().numpy()
                            logger.info(f"[CLASS] label ratio: {label_ratio}")
                            logger.info(f"[CLASS] pred  ratio: {pred_ratio}")

                    # pred_occ=result_dict['final_occ'][0]
                    # save_dir=osp.join(args.work_dir, 'val_vis')
                    # os.makedirs(save_dir, exist_ok=True)
                    # occ_shape = [100, 100, 8]
                    # save_occ_minimal(
                    #     save_dir,
                    #     pred_occ.reshape(*occ_shape),
                    #     f'val_SBT_pred')

                    loss_input = {"metas": data, "global_iter": global_iter}
                    for (
                        loss_input_key,
                        loss_input_val,
                    ) in cfg.loss_input_convertion.items():
                        loss_input.update({loss_input_key: result_dict[loss_input_val]})
                    loss, loss_dict = loss_func(loss_input)

                if "ms_final_occ" in result_dict:
                    for idx, pred in enumerate(result_dict["ms_final_occ"]):
                        pred_occ = pred
                        gt_occ = result_dict["ms_sampled_label"][idx]
                        occ_mask = result_dict["ms_occ_mask"][idx].flatten()
                        miou_metric._after_step(pred_occ, gt_occ, occ_mask)

                val_loss_list.append(loss.detach().cpu().numpy())
                if i_iter_val % print_freq == 0 and local_rank == 0:
                    logger.info(
                        "[EVAL] Epoch %d Iter %5d/%d: Loss: %.3f (%.3f)"
                        % (
                            epoch,
                            i_iter_val,
                            len(val_dataset_loader),
                            loss.item(),
                            np.mean(val_loss_list),
                        )
                    )
                    detailed_loss = []
                    for loss_name, loss_value in loss_dict.items():
                        detailed_loss.append(f"{loss_name}: {loss_value:.5f}")
                    detailed_loss = ", ".join(detailed_loss)
                    logger.info(detailed_loss)
                # # 早点结束，调试用
                # if i_iter_val == 10:
                #     break

        miou, iou2 = miou_metric._after_epoch()
        logger.info(f"mIoU: {miou}, iou2: {iou2}")
        logger.info("Current val loss is %.3f" % (np.mean(val_loss_list)))
        miou_metric.reset()

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    # Training settings
    parser = argparse.ArgumentParser(description="")
    parser.add_argument(
        "--py-config",
        default="/work/gm30/m30001/CoGaussian/cogaussian_opv2v/config/copg4d.py",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default="/work/gm30/m30001/CoGaussian/cogaussian_opv2v/out/0528",
    )
    parser.add_argument("--resume-from", type=str, default="")
    parser.add_argument("--iter-resume", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=555)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--dataset", type=str, default="OPV2V")
    args = parser.parse_args()
    print(args.work_dir)

    # print(args)
    # if ngpus > 1:
    #     torch.multiprocessing.spawn(main, args=(args,), nprocs=args.gpus)
    # else:
    #     main(0, args)

    # 自动兼容 OpenMPI 环境变量
    if "WORLD_SIZE" not in os.environ and "OMPI_COMM_WORLD_SIZE" in os.environ:
        os.environ["WORLD_SIZE"] = os.environ["OMPI_COMM_WORLD_SIZE"]
        print(f"Set WORLD_SIZE to {os.environ['WORLD_SIZE']}")
    if "RANK" not in os.environ and "OMPI_COMM_WORLD_RANK" in os.environ:
        os.environ["RANK"] = os.environ["OMPI_COMM_WORLD_RANK"]
        print(f"Set RANK to {os.environ['RANK']}")
    if "LOCAL_RANK" not in os.environ and "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ:
        os.environ["LOCAL_RANK"] = os.environ["OMPI_COMM_WORLD_LOCAL_RANK"]
        print(f"Set LOCAL_RANK to {os.environ['LOCAL_RANK']}")
    elif "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = "0"
        print("Set LOCAL_RANK to 0")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    print(f"WORLD SIZE: {world_size}")
    ngpus = world_size
    args.gpus = ngpus
    # 直接运行 main，而不是 spawn
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    print(f"Running main() on local_rank {local_rank}")
    main(local_rank, args)

