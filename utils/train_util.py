import os, time, argparse, os.path as osp, numpy as np
import torch
from mmcv.image.io import imread

import math
from math import tan, pi

from opv2v_dataset.opv2v_dataset import nb_process_label, point_cut




def get_meshgrid(ranges, grid, reso):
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

def info_to_device(input_data_dicts, cav_id_list, voxel_labels):

    cavs_imgs=[]
    cavs_img_shapes=[]
    cavs_projection_mats=[]
    
    
    
    
    
    #构造metas
    B, N, C, H, W = ego_imgs.shape
    metas = {}
    ego_projection_mats_list = []
    ego_img_shapes_list = []

    for batch_num in range(len(input_data_dicts)):
        ego_id = input_data_dicts[batch_num]["ego"]
        ego_projection_mats_list.append(input_data_dicts[batch_num][int(ego_id)]['img_metas']['lidar2img'])
        ego_img_shapes_list.append(input_data_dicts[batch_num][int(ego_id)]['img_metas']['img_shape'])         
    ego_projection_mats = torch.cat(ego_projection_mats_list, dim=0)
    ego_img_shapes = torch.cat(ego_img_shapes_list, dim=0) 

    metas['projection_mat'] = ego_projection_mats   
    metas['image_wh'] = ego_img_shapes 


    xyz = get_meshgrid([-20, -20, -2.3, 20, 20, 0.9], [100, 100, 8], 0.4)
    metas['voxel_xyz'] = torch.tensor(xyz, dtype=torch.float).repeat(B, 1, 1, 1, 1).cuda()# B, x, y, z, 3
    # metas['voxel_xyz'] = torch.tensor(xyz, dtype=torch.float).cuda().unsqueeze(0)#1, x, y, z, 3
    metas['voxel_labels'] = voxel_labels
    voxel_shape = metas['voxel_labels'].shape
    metas['voxel_cam_mask'] = torch.ones(*voxel_shape, dtype=torch.bool).cuda()#只是保留一个接口，后续需要可增加具体mask
    # metas['cam_positions'] = torch.ones(*imgs_ego.shape[:3]).cuda()#后续需要改(好像未用到)
    # metas['focal_positions'] = torch.ones(*imgs_ego.shape[:3]).cuda()#后续需要改(好像未用到)




    input_data_dicts_divice = []
    for b in range(len(input_data_dicts)):
        input_data_dicts_divice.append({"ego": input_data_dicts[b]["ego"], "cav_ids": []})
    batch_num = 0
    for cav_id_batch in cav_id_list:
        for cav_id in cav_id_batch:
            cav_id_int = int(cav_id)
            input_data_dicts_divice[batch_num]["cav_ids"].append(cav_id_int)
            input_data_dicts_divice[batch_num][cav_id_int] = {}
    
            cav_imgs, cav_img_metas = get_images(batch_num, cav_id, input_data_dicts)
        
            input_data_dicts_divice[batch_num][cav_id_int]["img_metas"] = cav_img_metas
            input_data_dicts_divice[batch_num][cav_id_int]["img"] = cav_imgs
            input_data_dicts_divice[batch_num][cav_id_int]["pos"] = input_data_dicts[batch_num][cav_id]["pos"]
        
            ##
            input_data_dicts_divice[batch_num][cav_id_int]["pos"] = torch.FloatTensor(input_data_dicts_divice[batch_num][cav_id_int]["pos"]).cuda()   
            input_data_dicts_divice[batch_num][cav_id_int]["img_metas"]["lidar2img"] = torch.FloatTensor(input_data_dicts_divice[batch_num][cav_id_int]["img_metas"]["lidar2img"]).unsqueeze(0).cuda()

            img_shapes = torch.FloatTensor(input_data_dicts_divice[batch_num][cav_id_int]["img_metas"]["img_shape"])
            input_data_dicts_divice[batch_num][cav_id_int]["img_metas"]["img_shape"]=img_shapes.permute(1,0)[:2].unsqueeze(0).permute(0, 2, 1).cuda()

        batch_num += 1
    return metas, input_data_dicts_divice
    
    
def get_images(batch_num, ego_id, input_data_dict):
    """Get image data of each cav

    Args:
        ego_id (int): Id of vehicle
        input_data_dict (dict): Input data

    Returns:
        ego_imgs: Image data
        ego_img_metas: Meta info of each images.
    """    
    
    ego_imgs_files = input_data_dict[batch_num][ego_id]["imgs"]
    ego_img_metas = input_data_dict[batch_num][ego_id]["img_metas"]
    ego_imgs = []
    for filename in ego_imgs_files:
        ego_imgs.append(
            imread(filename, 'unchanged').astype(np.float32)
        )
    ego_imgs_dict = {'img': ego_imgs, 'lidar2img': ego_img_metas['lidar2img'][0]}
    # ego_imgs = ego_imgs_dict['img']
    ego_imgs = [img.transpose(2, 0, 1) for img in ego_imgs]
    ego_imgs = torch.FloatTensor(np.array(ego_imgs)).cuda()
    # ego_imgs = ego_imgs.unsqueeze(0)
    return ego_imgs, ego_img_metas

def add_random_mask(tensor, mask):
    """Random mask augmentation to input depth

    Args:
        tensor (Tensor): Input depth
        mask (tensor): Mask tensor

    Returns:
        tensor: Masked tensor
    """    
    tensor_shape = tensor.shape
    mask_shape = mask.shape

    start_row = torch.randint(0, tensor_shape[1] - mask_shape[0], (1,)).item()
    start_col = torch.randint(0, tensor_shape[2] - mask_shape[1], (1,)).item()
    
    # tensor[0, start_row:start_row + mask_shape[0], start_col:start_col + mask_shape[1], :] = mask
    # 这里不知道为什么tensor的输入少了一个维度
    tensor[0, start_row:start_row + mask_shape[0], start_col:start_col + mask_shape[1]] = mask

    return tensor

def get_pvox(ego_id, input_data_dict):
    """Get predicted depth 

    Args:
        ego_id (int): Id of vehicle
        input_data_dict (dict): Input data

    Returns:
        ego_pvox: predicted depth data
    """    
    filename = input_data_dict[ego_id]["imgs"][0]
    # p_vox_fn = filename[:-11] + "pvox.npy" #没有pvox.npy
    p_vox_fn = filename[:-11] + "depthcamera0.npy"#这个有问题
    ego_pvox = np.load(p_vox_fn)
    ego_pvox = torch.FloatTensor(ego_pvox).cuda()
    ego_pvox = ego_pvox.unsqueeze(0)
    return ego_pvox



# Convert points to voxels:
def point2vox(p_xyz, 
              max_bound=np.array([20, 20, 0.9]), 
              min_bound=np.array([-20, -20, -2.5]), 
              grid_size=np.array([100, 100, 8]), 
              fill_label=0):
    """
    Convert point cloud coordinates to voxel grid representation.
    
    Parameters:
        p_xyz (np.ndarray): Input point cloud (N, 3) with x, y, z coordinates.
        max_bound (np.ndarray): Maximum boundary for x, y, z coordinates (default: [20, 20, 0.9]).
        min_bound (np.ndarray): Minimum boundary for x, y, z coordinates (default: [-20, -20, -2.5]).
        grid_size (np.ndarray): Size of the voxel grid for each axis (default: [100, 100, 8]).
        fill_label (int): Default fill label for empty voxels (default: 0).
    
    Returns:
        np.ndarray: Processed label grid representing voxelized point cloud.
    """
    
    # Compute the intervals for grid indexing
    crop_range = max_bound - min_bound
    intervals = crop_range / (grid_size - 1)
    
    # Initialize empty voxel occupancy
    empty_vox = np.full((p_xyz.shape[0], 1), 2, dtype=int)
    
    # Obtain occupancy label and grid indices
    occ_label, grid_indices_float = point_cut(empty_vox, p_xyz, min_bound, max_bound, intervals)
    grid_indices = np.floor(grid_indices_float).astype(int)

    # Create the processed label array
    processed_label = np.full(grid_size, fill_label, dtype=np.uint8)
    label_voxel_pairs = np.hstack([grid_indices, occ_label.reshape(-1, 1)])
    
    # Sort the pairs to ensure correct processing order
    label_voxel_pairs = label_voxel_pairs[np.lexsort((grid_indices[:, 0], 
                                                      grid_indices[:, 1], 
                                                      grid_indices[:, 2]))]
    
    # Apply occupancy labeling to the grid
    processed_label = nb_process_label(processed_label.copy(), label_voxel_pairs)
    
    return processed_label


# Convert depth maps to voxels:
def depth2vox(depth_list, lidar_height=2.3):
    """
    Convert a list of depth maps to a 3D voxel representation.
    
    Parameters:
        depth_list (list of np.ndarray): List of depth maps.
        lidar_height (float): Height offset for the lidar sensor (reference of coordinate system).
        
    Returns:
        np.ndarray: Voxel grid representing combined depth maps.
    """
    
    H, W = depth_list[0].shape[2], depth_list[0].shape[3]
    k = np.array([[W / (2.0 * tan(100 * pi / 360.0)), 0, W / 2.0],
                  [0, W / (2.0 * tan(100 * pi / 360.0)), H / 2.0],
                  [0, 0, 1]])
    
    # 2D pixel coordinates
    pixel_length = W * H
    u_coord = np.tile(np.arange(W - 1, -1, -1), (H, 1)).reshape(pixel_length)
    v_coord = np.tile(np.arange(H - 1, -1, -1)[:, None], (1, W)).reshape(pixel_length)
    
    all_rotated_points = []
    
    for i_img, depth in enumerate(depth_list):
        depth = depth.detach().cpu().numpy()
        depth = np.argmax(depth[0], axis=0).astype(np.float32) * 0.4
        
        if i_img == 0:  # front
            theta_z, translation = 0, np.array([2.5, 0, 1.0 - lidar_height])
        elif i_img == 1:  # right
            theta_z, translation = -100, np.array([0, -0.3, 1.8 - lidar_height])
        elif i_img == 2:  # left
            theta_z, translation = 100, np.array([0, 0.3, 1.8 - lidar_height])
        elif i_img == 3:  # rear
            theta_z, translation = 180, np.array([-2.2, 0, 1.5 - lidar_height])
        else:
            raise ValueError("Too many images: expected at most 4.")
        
        # Rotation matrix for each orientation
        theta_z_rad = math.radians(theta_z)
        R_z = np.array([
            [np.cos(theta_z_rad), -np.sin(theta_z_rad), 0],
            [np.sin(theta_z_rad), np.cos(theta_z_rad), 0],
            [0, 0, 1]
        ])
        
        # Project depth to 3D points
        p2d = np.array([u_coord, v_coord, np.ones_like(u_coord)])
        p3d = np.dot(np.linalg.inv(k), p2d) * depth.flatten()
        p3d = p3d.T
        mask = p3d[:, 2] < 20  # Only keep points within 20m
        p3d = p3d[mask]
        
        # Transform points with rotation and translation
        rotated_points = (R_z @ p3d.T).T + translation
        all_rotated_points.extend(rotated_points)

    # Convert all accumulated rotated points to voxel grid
    vox = point2vox(np.array(all_rotated_points))
    vox[vox > 0] = 1  # Ensure occupancy value consistency
    
    return vox
