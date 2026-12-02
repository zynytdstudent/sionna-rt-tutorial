"""
Sionna RT 快速上手脚本：覆盖图（RadioMap）真值生成 + CIR 导出
兼容 Sionna 1.x / 2.x；适配服务器无 GUI 环境（只存 .npy 和 .png，不弹预览）

用法:
    python sionna_rt_quickstart.py
    python sionna_rt_quickstart.py --scene munich --samples 2e7 --cell 1.0 --out ./sionna_out

输出 (默认 ./sionna_out):
    radio_map_path_gain.npy   形状 [num_tx, ny, nx]，线性刻度路径增益
    radio_map_rss.npy         形状 [num_tx, ny, nx]，单位 W
    sparse_samples.npy        稀疏采样点 (x, y, z, path_gain_dbm)，模拟测量数据
    cir_rx*.npy               各接收点的复数信道冲激响应
    radio_map.png             覆盖图可视化
"""

import argparse
import os
import sys

import numpy as np

# 强制 Mitsuba/DrJit 使用 CUDA 后端（避免无 GPU 环境或旧 LLVM 报错）
import os
os.environ.setdefault("MI_PY_DRJIT_VARIANT", "cuda")

import sionna
import sionna.rt  # 确保 rt 子模块加载，暴露 sionna.rt.scene
from sionna.rt import (
    Transmitter,
    Receiver,
    PlanarArray,
    RadioMapSolver,
    PathSolver,
    load_scene,
)


def to_numpy(x):
    """兼容 TensorFlow Tensor / DrJit TensorXf / numpy"""
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def pick_scene(name):
    """按优先级找一个可用的内置场景，避免写死场景名"""
    candidates = [name, "simple_street_canyon", "munich", "etoile", "box"]
    for c in candidates:
        scene_obj = getattr(sionna.rt.scene, c, None)
        if scene_obj is not None:
            return scene_obj, c
    raise RuntimeError("找不到任何内置场景，请检查 Sionna RT 安装")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="simple_street_canyon")
    parser.add_argument("--samples", type=float, default=1e7,
                        help="每个发射机的射线采样数，越大越平滑但更耗显存")
    parser.add_argument("--cell", type=float, default=2.0, help="覆盖图网格尺寸 (m)")
    parser.add_argument("--size", type=float, nargs=2, default=[200.0, 200.0],
                        help="覆盖图覆盖范围 (m)")
    parser.add_argument("--out", default="./sionna_out")
    parser.add_argument("--freq", type=float, default=3.5e9, help="载波频率 (Hz)")
    parser.add_argument("--show", action="store_true", help="本地运行时直接弹窗显示覆盖图")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print(f"[info] sionna={getattr(sionna, '__version__', 'unknown')}")

    # ---- 1. 加载场景 ----
    scene_fn, scene_name = pick_scene(args.scene)
    scene = load_scene(scene_fn)
    try:
        scene.frequency = args.freq
    except Exception as e:
        print(f"[warn] 设置频率失败: {e}")
    print(f"[info] 场景={scene_name}, 频率={args.freq/1e9:.2f} GHz")

    # ---- 2. 天线阵列与发射机 ----
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    tx = Transmitter(name="tx", position=[0.0, 0.0, 10.0], power_dbm=30.0)
    scene.add(tx)

    # ---- 3. 计算覆盖图（这就是论文里的 radio map 真值） ----
    rm_solver = RadioMapSolver()
    rm = rm_solver(
        scene,
        center=[0.0, 0.0, 0.0],
        orientation=[0.0, 0.0, 0.0],
        size=args.size,
        cell_size=(args.cell, args.cell),
        samples_per_tx=int(args.samples),
        max_depth=3,
        los=True,
        specular_reflection=True,
    )
    pg = to_numpy(rm.path_gain)      # [num_tx, ny, nx]
    rss = to_numpy(rm.rss)
    np.save(os.path.join(args.out, "radio_map_path_gain.npy"), pg)
    np.save(os.path.join(args.out, "radio_map_rss.npy"), rss)
    print(f"[ok] path_gain shape={pg.shape}, 范围={np.nanmin(pg):.3e} ~ {np.nanmax(pg):.3e}")

    # ---- 4. 稀疏采样点（模拟真实测量，用于训练 NeRF / 3DGS） ----
    try:
        result = rm.sample_positions(num_pos=500, metric="path_gain", seed=1)
        pos, cell_ids = result[0], result[1]   # 2.0 返回2个值，2.2 返回3个
        pos = to_numpy(pos)[0]           # [num_pos, 3]
        idx = to_numpy(cell_ids)[0]      # [num_pos, 2] -> (row, col)
        vals_db = 10 * np.log10(np.maximum(pg[0, idx[:, 0], idx[:, 1]], 1e-12))
        sparse = np.column_stack([pos, vals_db])
        np.save(os.path.join(args.out, "sparse_samples.npy"), sparse)
        print(f"[ok] 稀疏采样点 shape={sparse.shape}，列=(x, y, z, path_gain_dB)")
    except Exception as e:
        print(f"[warn] 采样失败（不影响主输出）: {e}")

    # ---- 5. 可视化 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = rm.show(metric="path_gain", vmin=-100.0)
        fig.savefig(os.path.join(args.out, "radio_map.png"), dpi=120, bbox_inches="tight")
        print("[ok] 覆盖图已保存 radio_map.png")
        if args.show:
            print("[info] 弹窗显示覆盖图，关闭窗口后程序继续")
            plt.show()
        plt.close(fig)
    except Exception as e:
        print(f"[warn] 可视化跳过: {e}")

    # ---- 6. 几条链路的 CIR ----
    try:
        rx_positions = [[10.0, 10.0, 1.5], [30.0, -20.0, 1.5], [-25.0, 40.0, 1.5]]
        for i, p in enumerate(rx_positions):
            scene.add(Receiver(name=f"rx{i}", position=p))
        solver = PathSolver()
        paths = solver(scene, max_depth=3, los=True, specular_reflection=True)
        cir = paths.cir()
        if isinstance(cir, tuple):   # 2.0 返回 (real, imag)
            cir = to_numpy(cir[0]) + 1j * to_numpy(cir[1])
        else:
            cir = to_numpy(cir)
        np.save(os.path.join(args.out, "cir_all.npy"), cir)
        print(f"[ok] CIR shape={cir.shape} (复数，含多径)")
    except Exception as e:
        print(f"[warn] CIR 计算跳过: {e}")

    print(f"[done] 输出目录: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
