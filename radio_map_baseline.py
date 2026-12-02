"""
频谱地图重建 baseline：从稀疏测量点插值重建完整路径增益地图，与 Sionna RT 真值对比

输入（来自 sionna_rt_quickstart.py）：
    sparse_samples.npy         [N, 4] (x, y, z, path_gain_dB) 稀疏测量点
    radio_map_path_gain.npy    [1, ny, nx] 完整真值（线性刻度）

输出：
    baseline_results.txt       各方法 RMSE 对比表
    reconstructed_maps.png     真值 + 4 种重建结果的可视化
    robustness.txt             鲁棒性测试（随机丢弃测量点）

用法：
    python radio_map_baseline.py --data ./sionna_local_test --size 100 --cell 10
"""

import argparse
import os

import numpy as np

from scipy.interpolate import griddata, RBFInterpolator


def db_to_linear(db):
    return 10.0 ** (db / 10.0)


def linear_to_db(lin):
    return 10.0 * np.log10(np.maximum(lin, 1e-12))


def compute_cell_centers(size, cell):
    """生成网格中心坐标，与 Sionna PlanarRadioMap 对齐"""
    n = int(round(size / cell))
    centers = -size / 2 + (np.arange(n) + 0.5) * cell
    return centers


def rmse_db(pred_db, true_db):
    """dB 域 RMSE"""
    return float(np.sqrt(np.mean((pred_db - true_db) ** 2)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="./sionna_local_test")
    parser.add_argument("--size", type=float, default=100.0, help="地图边长 (m)")
    parser.add_argument("--cell", type=float, default=10.0, help="网格尺寸 (m)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-samples", type=int, default=None,
                        help="只用前 N 个稀疏点（测量点远少于网格 cell 时才有稀疏重建意义）")
    args = parser.parse_args()

    # ---- 1. 加载数据 ----
    sparse = np.load(os.path.join(args.data, "sparse_samples.npy"))
    pg = np.load(os.path.join(args.data, "radio_map_path_gain.npy"))
    true_db = linear_to_db(pg[0])  # [ny, nx]
    ny, nx = true_db.shape

    if args.n_samples is not None:
        sparse = sparse[:args.n_samples]

    pts_xy = sparse[:, :2]         # [N, 2]
    vals_db = sparse[:, 3]         # [N]

    # 网格中心（因为 Sionna 的 row 对应 y，col 对应 x）
    xs = compute_cell_centers(args.size, args.cell)   # x 方向 (col)
    ys = compute_cell_centers(args.size, args.cell)   # y 方向 (row)
    grid_x, grid_y = np.meshgrid(xs, ys)              # [ny, nx]
    query = np.column_stack([grid_x.ravel(), grid_y.ravel()])

    print(f"[info] 稀疏点={len(vals_db)}, 真值网格={ny}x{nx}, "
          f"RMSE单位=dB")

    # ---- 2. 校验坐标映射（稀疏点增益是否来自对应 cell 真值）----
    col_idx = np.clip(np.floor((pts_xy[:, 0] + args.size / 2) / args.cell).astype(int), 0, nx - 1)
    row_idx = np.clip(np.floor((pts_xy[:, 1] + args.size / 2) / args.cell).astype(int), 0, ny - 1)
    check = true_db[row_idx, col_idx]
    err = np.mean(np.abs(check - vals_db))
    print(f"[info] 坐标映射校验: 平均绝对误差={err:.4f} dB "
          f"({'OK' if err < 1 else '注意: 映射可能有偏差'})")

    # ---- 3. 插值重建（4 种方法）----
    def interpolate(method, points=pts_xy, values=vals_db):
        if method == "rbf":
            rbf = RBFInterpolator(points, values, kernel="thin_plate_spline", smoothing=0.0)
            return rbf(query).reshape(ny, nx)
        return griddata(points, values, query, method=method).reshape(ny, nx)

    methods = ["nearest", "linear", "cubic", "rbf"]
    preds = {}
    for m in methods:
        valid = ~np.isnan(interpolate(m).ravel())
        pred = interpolate(m)
        preds[m] = pred

    # ---- 4. 主结果表 ----
    lines = []
    lines.append("=" * 60)
    lines.append("频谱地图重建 baseline — RMSE 对比（dB 域，越小越好）")
    lines.append("=" * 60)
    lines.append(f"稀疏测量点: {len(vals_db)} 个 / 全网格: {ny * nx} 个 cell")
    lines.append(f"{'方法':<12} {'RMSE(dB)':>12} {'有效cell':>12}")
    lines.append("-" * 60)
    for m in methods:
        pred = preds[m]
        valid = ~np.isnan(pred)
        r = rmse_db(pred[valid], true_db[valid])
        lines.append(f"{m:<12} {r:>12.3f} {valid.sum():>12d}")
    lines.append("=" * 60)
    result_text = "\n".join(lines)
    print(result_text)
    with open(os.path.join(args.data, "baseline_results.txt"), "w", encoding="utf-8") as f:
        f.write(result_text + "\n")

    # ---- 5. 鲁棒性测试：随机丢弃测量点 ----
    rng = np.random.default_rng(args.seed)
    robust_lines = []
    robust_lines.append("=" * 60)
    robust_lines.append("鲁棒性测试 — 随机丢弃测量点后的 RMSE(dB)")
    robust_lines.append("=" * 60)
    robust_lines.append(f"{'保留比例':<10} {'linear':>10} {'cubic':>10} {'rbf':>10}")
    robust_lines.append("-" * 60)
    for keep in [1.0, 0.7, 0.5, 0.3]:
        n_keep = int(len(vals_db) * keep)
        idx = rng.choice(len(vals_db), n_keep, replace=False)
        p_pts, p_vals = pts_xy[idx], vals_db[idx]
        row = [f"{keep:<10.0%}"]
        for m in ["linear", "cubic", "rbf"]:
            pred = interpolate(m, p_pts, p_vals)
            valid = ~np.isnan(pred)
            r = rmse_db(pred[valid], true_db[valid])
            row.append(f"{r:>10.3f}")
        robust_lines.append("".join(row))
    robust_lines.append("=" * 60)
    robust_text = "\n".join(robust_lines)
    print(robust_text)
    with open(os.path.join(args.data, "robustness.txt"), "w", encoding="utf-8") as f:
        f.write(robust_text + "\n")

    # ---- 6. 可视化 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
        all_data = [("GT (Sionna RT)", true_db)] + [(m.upper(), preds[m]) for m in methods]
        for ax, (title, data) in zip(axes, all_data):
            im = ax.imshow(data, origin="lower", cmap="inferno",
                           extent=[-args.size / 2, args.size / 2,
                                   -args.size / 2, args.size / 2],
                           vmin=-100, vmax=-60)
            ax.set_title(title, fontsize=13)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
        plt.colorbar(im, ax=axes[-1], label="Path gain (dB)")
        fig.suptitle("Radio map reconstruction from sparse samples", fontsize=15)
        fig.tight_layout()
        out_png = os.path.join(args.data, "reconstructed_maps.png")
        fig.savefig(out_png, dpi=110, bbox_inches="tight")
        print(f"[ok] 可视化已保存: {out_png}")
    except Exception as e:
        print(f"[warn] 可视化跳过: {e}")

    print(f"[done] 结果目录: {os.path.abspath(args.data)}")


if __name__ == "__main__":
    main()
