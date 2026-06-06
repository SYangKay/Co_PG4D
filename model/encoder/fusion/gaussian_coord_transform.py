import torch
# from scipy.spatial.transform import Rotation as R

# def quat_mul(q1, q2):
#     # q = q1 ⊗ q2, xyzw
#     x1, y1, z1, w1 = q1.unbind(-1)
#     x2, y2, z2, w2 = q2.unbind(-1)

#     x = w1*x2 + x1*w2 + y1*z2 - z1*y2
#     y = w1*y2 - x1*z2 + y1*w2 + z1*x2
#     z = w1*z2 + x1*y2 - y1*x2 + z1*w2
#     w = w1*w2 - x1*x2 - y1*y2 - z1*z2

#     return torch.stack([x, y, z, w], dim=-1)


# def transform_gaussians_to_ego(
#     means: torch.Tensor,              # (B, N, 3)
#     rotations: torch.Tensor,          # (B, N, 4), xyzw
#     ego_to_cav_projection: torch.Tensor,  # (B, 4, 4)
# ):
#     B, N, _ = means.shape

#     # ---- CAV -> Ego transform ----
#     cav_to_ego = torch.inverse(ego_to_cav_projection)  # (B, 4, 4)
#     cav_to_ego = cav_to_ego.unsqueeze(1).expand(-1, N, -1, -1)

#     # ---- mean ----
#     ones = torch.ones(B, N, 1, device=means.device, dtype=means.dtype)
#     means_h = torch.cat([means, ones], dim=-1)
#     means_ego = (cav_to_ego @ means_h[..., None]).squeeze(-1)[..., :3]

#     # ---- rotation ----
#     R_mat = cav_to_ego[:, :, :3, :3].reshape(-1, 3, 3).cpu().numpy()
#     q_cav2ego = R.from_matrix(R_mat).as_quat()          # (B*N, 4), xyzw
#     q_cav2ego = torch.tensor(q_cav2ego, device=rotations.device, dtype=rotations.dtype)

#     q_gauss = rotations.reshape(B * N, 4)
#     r_ego = quat_mul(q_cav2ego, q_gauss)

#     # 必须 normalize
#     r_ego = r_ego / r_ego.norm(dim=-1, keepdim=True)
#     r_ego = r_ego.view(B, N, 4)

#     return means_ego, r_ego

import torch

def euler_to_rotmat_zyx(roll, pitch, yaw):
    """
    ZYX: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    roll,pitch,yaw: (...,) radians
    return: (...,3,3)
    """
    sr, cr = torch.sin(roll),  torch.cos(roll)
    sp, cp = torch.sin(pitch), torch.cos(pitch)
    sy, cy = torch.sin(yaw),   torch.cos(yaw)

    Rx = torch.stack([
        torch.ones_like(cr), torch.zeros_like(cr), torch.zeros_like(cr),
        torch.zeros_like(cr), cr, -sr,
        torch.zeros_like(cr), sr, cr
    ], dim=-1).reshape(roll.shape + (3,3))

    Ry = torch.stack([
        cp, torch.zeros_like(cp), sp,
        torch.zeros_like(cp), torch.ones_like(cp), torch.zeros_like(cp),
        -sp, torch.zeros_like(cp), cp
    ], dim=-1).reshape(pitch.shape + (3,3))

    Rz = torch.stack([
        cy, -sy, torch.zeros_like(cy),
        sy,  cy, torch.zeros_like(cy),
        torch.zeros_like(cy), torch.zeros_like(cy), torch.ones_like(cy)
    ], dim=-1).reshape(yaw.shape + (3,3))

    return Rz @ Ry @ Rx


def quat_mul(q1, q2):
    # xyzw
    x1,y1,z1,w1 = q1.unbind(-1)
    x2,y2,z2,w2 = q2.unbind(-1)
    return torch.stack([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ], dim=-1)

def rotmat_to_quat(R):
    """
    R: (...,3,3) -> (...,4) xyzw
    稳一点的实现：用 trace 分支（避免 qw 很小导致爆炸）
    """
    m00, m01, m02 = R[...,0,0], R[...,0,1], R[...,0,2]
    m10, m11, m12 = R[...,1,0], R[...,1,1], R[...,1,2]
    m20, m21, m22 = R[...,2,0], R[...,2,1], R[...,2,2]

    trace = m00 + m11 + m22

    # default branch (trace > 0)
    qw = torch.sqrt(torch.clamp(trace + 1.0, min=1e-12)) * 0.5
    qx = (m21 - m12) / (4.0*qw + 1e-12)
    qy = (m02 - m20) / (4.0*qw + 1e-12)
    qz = (m10 - m01) / (4.0*qw + 1e-12)

    q = torch.stack([qx, qy, qz, qw], dim=-1)
    return q / (q.norm(dim=-1, keepdim=True) + 1e-12)


def pose_to_T_world_from_body(cav_pos, yaw_sign=1.0):
    """
    cav_pos: (N,6) [x,y,z,roll,yaw,pitch] in degrees (CARLA map coordinate)
    返回 T_world_from_body: (N,4,4)
    yaw_sign: 如果你发现左右镜像/方向反了，先试 yaw_sign=-1.0
    """
    t = cav_pos[:, 0:3]
    roll  = torch.deg2rad(cav_pos[:, 3])
    yaw   = torch.deg2rad(cav_pos[:, 4]) * yaw_sign
    pitch = torch.deg2rad(cav_pos[:, 5])

    Rwb = euler_to_rotmat_zyx(roll, pitch, yaw)  # (N,3,3)

    T = torch.eye(4, device=cav_pos.device, dtype=cav_pos.dtype).unsqueeze(0).repeat(cav_pos.size(0),1,1)
    T[:, :3, :3] = Rwb
    T[:, :3,  3] = t
    return T


def transform_gaussians_to_ego(
    means,       # (N_cav, N_gauss, 3) in each CAV frame
    rotations,   # (N_cav, N_gauss, 4) xyzw in each CAV frame
    cav_pos,     # (N_cav, 6) [x,y,z,roll,yaw,pitch] deg in world/map
    yaw_sign=1.0 # 方向不对就改 -1.0
):
    device = means.device
    dtype  = means.dtype
    cav_pos = cav_pos.to(device=device, dtype=dtype)

    # T_world_from_cav, T_world_from_ego
    Twc = pose_to_T_world_from_body(cav_pos, yaw_sign=yaw_sign)            # (N,4,4)
    Twe = Twc[0:1]                                                         # (1,4,4)

    # T_ego_from_cav = inv(T_world_from_ego) @ T_world_from_cav
    T_ego_from_cav = torch.linalg.inv(Twe) @ Twc                            # (N,4,4)
    R = T_ego_from_cav[:, :3, :3]                                           # (N,3,3)
    t = T_ego_from_cav[:, :3,  3]                                           # (N,3)

    # means: p_ego = R * p_cav + t
    means_ego = torch.einsum("nij,nkj->nki", R, means) + t[:, None, :]

    # rotations: q_ego = q(R) ⊗ q_gauss
    q_cav2ego = rotmat_to_quat(R)                                           # (N,4)
    q_cav2ego = q_cav2ego[:, None, :].expand_as(rotations)                  # (N,G,4)
    rot_ego = quat_mul(q_cav2ego.reshape(-1,4), rotations.reshape(-1,4)).view_as(rotations)
    rot_ego = rot_ego / (rot_ego.norm(dim=-1, keepdim=True) + 1e-12)

    return means_ego, rot_ego
