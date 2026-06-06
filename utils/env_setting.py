import os, time, os.path as osp

import warnings

warnings.filterwarnings("ignore")

import torch
import torch.distributed as dist

from mmengine.runner import set_random_seed
from mmengine import Config
from mmengine.logging import MMLogger

def pass_print(*args, **kwargs):
    pass

def global_setting(
    args,
    local_rank,
):
    print("====== ENVIRONMENT CHECK ======")
    for key in [
        "MASTER_ADDR",
        "MASTER_PORT",
        "WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
        "OMPI_COMM_WORLD_RANK",
    ]:
        print(f"{key} = {os.environ.get(key)}")
    print("===============================")

    # 自动从 OpenMPI 环境导入
    for k, v in [
        ("WORLD_SIZE", "OMPI_COMM_WORLD_SIZE"),
        ("RANK", "OMPI_COMM_WORLD_RANK"),
        ("LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK"),
    ]:
        if k not in os.environ and v in os.environ:
            os.environ[k] = os.environ[v]
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = "0"

    distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
    print(f"distributed training: {distributed}!!!!!!!!!!")
    # global settings
    set_random_seed(args.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    # load config
    cfg = Config.fromfile(args.py_config)
    cfg.work_dir = args.work_dir
    # args.work_dir = args.work_dir+f'/{timestamp_day}'

    # 分布式训练设置
    # init DDP
    use_ddp = False
    if args.gpus > 1:
        use_ddp = True
        ip = os.environ.get("MASTER_ADDR", "127.0.0.1")
        port = os.environ.get("MASTER_PORT", "20507")

        torch.cuda.set_device(local_rank)
        world_size = int(os.environ["WORLD_SIZE"])
        rank = int(os.environ["RANK"])
        dist.init_process_group(
            backend="nccl",
            init_method=f"tcp://{ip}:{port}",
            world_size=world_size,
            rank=rank,
        )
        print(
            f"[Rank {dist.get_rank()}] Using device {local_rank}/{torch.cuda.get_device_name(local_rank)}"
        )

        if local_rank != 0:
            import builtins

            builtins.print = pass_print
    else:
        use_ddp = False
        world_size = 1

    # rank为0的主节点创建工作目录，保存配置文件，并生存tensorboard writer对象（用于保存日志）
    if local_rank == 0:
        os.makedirs(args.work_dir, exist_ok=True)
        cfg.dump(osp.join(args.work_dir, osp.basename(args.py_config)))
        from misc.tb_wrapper import WrappedTBWriter

        writer = WrappedTBWriter("selfocc", log_dir=osp.join(args.work_dir, "tf"))
        WrappedTBWriter._instance_dict["selfocc"] = writer
    else:
        writer = None
   
    # 日志记录
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_file = osp.join(args.work_dir, f"{timestamp}.log")
    logger = MMLogger("selfocc", log_file=log_file)
    MMLogger._instance_dict["selfocc"] = logger
    
    return cfg, use_ddp, writer, world_size, logger