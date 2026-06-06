import os, numpy as np, pyvista as pv, torch
from PIL import Image
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt

# —— 若用 OSMesa 离屏渲染（推荐，无需 Xvfb），在 import 前设环境变量 ——
os.environ["PYVISTA_OFF_SCREEN"] = "true"
os.environ["PYVISTA_USE_OSMESA"] = "true"
os.environ.pop("DISPLAY", None)


# ===== 你的 OPV2V 颜色表（含中文注释）=====
def get_opv2v_colormap():
    return np.array([
        [  0,   0,   0],   # 0 Unlabeled        黑色
        [128, 128, 128],   # 1 Building         灰色
        [139,  69,  19],   # 2 Fence            棕色
        [144, 238, 144],   # 3 Terrain          草绿色
        [255, 192, 203],   # 4 Pole             粉红色
        [128,  64, 128],   # 5 Road             深紫灰
        [244,  35, 232],   # 6 SideWalk         浅紫色
        [107, 142,  35],   # 7 Vegetation       橄榄绿
        [  0,   0, 142],   # 8 Vehicles         深蓝色
        [102, 102, 156],   # 9 Wall             灰紫色
        [190, 153, 153],   # 10 GuardRail       灰粉色
        [220, 220,   0],   # 11 TrafficSign     亮黄色
        [150, 100, 100],   # 12 Bridge          棕灰色
    ], dtype=np.uint8)

# 类别名称（中英对照，与你给的一致）
OPV2V_LABEL_NAMES = [
    "0: Unlabeled 未标注",
    "1: Building 建筑",
    "2: Fence 栅栏",
    "3: Terrain 地形",
    "4: Pole 电线杆",
    "5: Road 道路",
    "6: SideWalk 人行道",
    "7: Vegetation 植被",
    "8: Vehicles 车辆",
    "9: Wall 墙",
    "10: GuardRail 护栏",
    "11: TrafficSign 交通标志",
    "12: Bridge 桥梁",
]


def _make_legend_image(save_path, lut_rgb, label_names, dpi=150, font_size=14):
    """
    用 Matplotlib 生成紧凑的 legend 图片（竖排）。
    """
    n = len(label_names)
    fig, ax = plt.subplots(figsize=(4, n * 0.4), dpi=dpi)
    ax.axis("off")

    for i, name in enumerate(label_names):
        c = (lut_rgb[i] / 255.0).tolist()
        ax.add_patch(plt.Rectangle((0, i), 0.3, 0.8, color=c))
        ax.text(0.35, i+0.4, name, va="center", ha="left", fontsize=font_size)

    ax.set_xlim(0, 5)
    ax.set_ylim(0, n)
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)



def _concat_images_horiz(left_path, right_path, out_path, right_target_height=None):
    """把两张图横向拼接；可把右图按主图高度缩放后再拼接。"""
    left = Image.open(left_path).convert("RGB")
    right = Image.open(right_path).convert("RGB")

    if right_target_height is not None:
        w, h = right.size
        new_h = right_target_height
        new_w = int(w * (new_h / h))
        right = right.resize((new_w, new_h), resample=Image.LANCZOS)

    W = left.width + right.width
    H = max(left.height, right.height)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width, 0))
    canvas.save(out_path)


def save_occ_minimal(path, vox_sem, name,
                     voxel_size=(0.5,0.5,0.5), origin=(-50,-50,-5),
                     window_size=(1920, 1200), scale=3.0, cube_scale=1.0,
                     flip_y=False,
                     flip_x=True,
                     add_legend=True):
    """
    渲染语义 OCC，并在右侧拼接颜色标注条（可关闭 add_legend）。
    vox_sem: [X,Y,Z] int (0..12, 0=empty)
    scale:   PyVista 超采样导出倍数
    """
    os.makedirs(path, exist_ok=True)
    out_main = os.path.join(path, f'{name}_main.png')
    out_final = os.path.join(path, f'{name}.png')
    legend_tmp = os.path.join(path, f'{name}_legend_tmp.png')

    if isinstance(vox_sem, torch.Tensor):
        vox_sem = vox_sem.detach().cpu().numpy()

    X, Y, Z = vox_sem.shape
    xx, yy, zz = np.meshgrid(np.arange(X), np.arange(Y), np.arange(Z), indexing="ij")
    mask = vox_sem > 0

    # 空图：仍输出底图与（可选）标注条
    if not np.any(mask):
        plotter = pv.Plotter(off_screen=True, window_size=window_size)
        plotter.set_background("white")
        plotter.show(auto_close=False)
        plotter.screenshot(out_main, scale=scale)
        plotter.close()

        if add_legend:
            _make_legend_image(legend_tmp, get_opv2v_colormap(), OPV2V_LABEL_NAMES, dpi=300)
            _concat_images_horiz(out_main, legend_tmp, out_final, right_target_height=Image.open(out_main).height)
            os.remove(legend_tmp)
            # 可选：删除中间图
            os.remove(out_main)
        else:
            os.replace(out_main, out_final)
        return

    # 坐标与颜色
    pts = np.stack([xx[mask], yy[mask], zz[mask]], axis=1).astype(np.float32)
    vs  = np.array(voxel_size, np.float32)
    org = np.array(origin, np.float32)
    pts = pts*vs + vs/2.0 + org
    if flip_y:
        pts[:,1] *= -1
    if flip_x:
        pts[:,0] *= -1
    labels = vox_sem[mask]
    colors = get_opv2v_colormap()[labels]

    # glyph 渲染
    cube = pv.Cube(center=(0,0,0),
                   x_length=voxel_size[0]*cube_scale,
                   y_length=voxel_size[1]*cube_scale,
                   z_length=voxel_size[2]*cube_scale)
    pd = pv.PolyData(pts); pd['rgb'] = colors
    glyph = pd.glyph(geom=cube, scale=False, orient=False)

    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.set_background("white")
    plotter.add_mesh(glyph, scalars='rgb', rgb=True, show_edges=False, smooth_shading=True)
    try: plotter.enable_anti_aliasing()
    except: pass
    plotter.enable_eye_dome_lighting()

    # 自动相机：根据数据范围居中、等比例、合适距离
    xmin,xmax, ymin,ymax, zmin,zmax = glyph.bounds
    cx, cy, cz = (xmin+xmax)/2, (ymin+ymax)/2, (zmin+zmax)/2
    dx, dy, dz = xmax-xmin, ymax-ymin, zmax-zmin
    maxd = max(dx, dy, dz, 1e-6)

    plotter.set_focus((cx, cy, cz))
    cam_pos = (cx + 1.8*maxd, cy + 0.0, cz + 1.2*maxd)
    plotter.set_position(cam_pos)
    plotter.set_viewup((0,0,1))

    plotter.show(auto_close=False)
    plotter.screenshot(out_main, scale=scale)
    plotter.close()

    # 生成颜色标注并与主图拼接
    if add_legend:
        _make_legend_image(legend_tmp, get_opv2v_colormap(), OPV2V_LABEL_NAMES, dpi=300)
        main_h = Image.open(out_main).height
        _concat_images_horiz(out_main, legend_tmp, out_final, right_target_height=main_h)
        os.remove(legend_tmp)
        # 可选：删除中间图
        os.remove(out_main)
    else:
        os.replace(out_main, out_final)