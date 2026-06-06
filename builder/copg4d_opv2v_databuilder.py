import torch
from opv2v_dataset.opv2v_dataset import OPV2V, custom_collate_fn

def build (train_dataloader_config,
          val_dataloader_config,
          dist=False,
          gps_noise_std = 0,
    ):
    """Build dataloader

    Args:
        train_dataloader_config (dict): Train dataloder config
        val_dataloader_config (dict): Validation dataloader config
        dist (bool, optional): Whether to use distributed training. Defaults to False.
        gps_noise_std (int, optional): Standard deviation of GPS noise. Defaults to 0.

    Returns:
        train_dataset_loader: Dataloader of train set
        val_dataset_loader: Dataloader of validation set
    """    

    train_dataset = OPV2V(params=train_dataloader_config, train=True, gps_noise_std = gps_noise_std)

    val_dataset = OPV2V(params=val_dataloader_config,train=False, gps_noise_std = gps_noise_std)

    if dist.is_initialized():    
    #     sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, drop_last=True)
    #     val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, drop_last=False)
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset,
            num_replicas=torch.distributed.get_world_size(),
            rank=torch.distributed.get_rank(),
            shuffle=True,
            drop_last=True,
        )
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            val_dataset,
            num_replicas=torch.distributed.get_world_size(),
            rank=torch.distributed.get_rank(),
            shuffle=False,
            drop_last=False,
        )
    else:
        train_sampler = None
        val_sampler = None

    shuffle_train = train_dataloader_config.get("shuffle", True) and not dist.is_initialized()
    shuffle_val = val_dataloader_config.get("shuffle", False) and not dist.is_initialized()

    train_dataset_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_size=train_dataloader_config["batch_size"],
        collate_fn=custom_collate_fn,
        shuffle=shuffle_train,
        sampler=train_sampler,
        num_workers=train_dataloader_config["num_workers"],
        pin_memory=True
    )
    val_dataset_loader = torch.utils.data.DataLoader(
        dataset=val_dataset,
        batch_size=val_dataloader_config["batch_size"],
        collate_fn=custom_collate_fn,
        shuffle=shuffle_val,
        sampler=val_sampler,
        num_workers=val_dataloader_config["num_workers"],
        pin_memory=True,
    )

    return train_dataset_loader, val_dataset_loader
