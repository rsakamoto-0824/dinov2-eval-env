"""手順1: 露光機×成膜チャンバー×熱処理チャンバーの Lot の並び（学習期間 360 Lot → 量産期間 1,200 Lot）を模擬する。

使い方: python p1_generate.py
出力  : work/process.npz, results/lots.csv, results/process_config.json, results/chamber_differences.csv,
        results/figures/01_chamber_fields.png
"""
from __future__ import annotations

import logging
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pg_common import (ANNEAL_CHAMBERS, DEPOSITION_CHAMBERS, FIGURE_DIR, RESULT_DIR, TRANSFORM_LABELS, WORK_DIR,
                       ProcessConfig, save_config, simulate)

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["font.family"] = ["Hiragino Sans", "Yu Gothic", "Meiryo", "Noto Sans CJK JP", "DejaVu Sans"]
QUIVER_SCALE_NM = 45.0


def rms(dx, dy) -> float:
    return float(np.sqrt(np.mean(dx ** 2 + dy ** 2)))


def plot_chambers(geo, chambers: dict) -> None:
    """チャンバーごとの歪み（真の値）を矢印で描く。上段が成膜、下段が熱処理。"""
    rows = [DEPOSITION_CHAMBERS, ANNEAL_CHAMBERS]
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.5))
    xy = geo.points
    for r, row in enumerate(rows):
        for k in range(5):
            ax = axes[r, k]
            ax.set_xticks([]), ax.set_yticks([])
            if k >= len(row):
                ax.axis("off")
                continue
            name, pattern, transform = row[k]
            dx, dy = chambers[name]
            ax.quiver(xy[:, 0], xy[:, 1], dx, dy, angles="xy", scale=QUIVER_SCALE_NM, width=0.004,
                      color="tab:blue" if r == 0 else "tab:red")
            ax.add_patch(plt.Circle((0, 0), geo.radius, fill=False, lw=0.8, color="gray"))
            ax.set_xlim(-geo.radius * 1.05, geo.radius * 1.05)
            ax.set_ylim(-geo.radius * 1.05, geo.radius * 1.05)
            ax.set_aspect("equal")
            ax.set_title(f"{name}（{pattern[2:]}の{TRANSFORM_LABELS[transform]}）RMS {rms(dx, dy):.1f}nm", fontsize=9)
    fig.suptitle("チャンバーごとの歪み（真の値）。同じ装置のチャンバーは、同じ形の回転・反転か、ほぼ同じ形", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_chamber_fields.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    config = ProcessConfig()
    for folder in (WORK_DIR, RESULT_DIR, FIGURE_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    sim = simulate(config)
    geo, lots, chambers = sim["geo"], sim["lots"], sim["chambers"]
    np.savez(WORK_DIR / "process.npz", **{k: sim[k] for k in ("true_x", "true_y", "meas_x", "meas_y", "wafer_lot",
                                                               "wafer_measured")})
    lots.to_csv(RESULT_DIR / "lots.csv", index=False)
    geo.layout.to_csv(RESULT_DIR / "layout.csv", index=False)
    geo.shots.to_csv(RESULT_DIR / "shots.csv", index=False)
    save_config(config, RESULT_DIR / "process_config.json")

    # 同じ工程のチャンバーどうしの違いの大きさ（FB で補正できる部分とできない部分）
    import pandas as pd
    rows = []
    for group in (DEPOSITION_CHAMBERS, ANNEAL_CHAMBERS):
        for a, b in combinations(group, 2):
            dx, dy = chambers[a[0]][0] - chambers[b[0]][0], chambers[a[0]][1] - chambers[b[0]][1]
            fx, fy = geo.from_coef(geo.to_coef(dx, dy))
            relation = "別の装置" if a[1] != b[1] else (
                "ほぼ同じ" if a[2] == b[2] else f"{TRANSFORM_LABELS[b[2] if a[2] == 'none' else a[2]]}")
            rows.append({"chamber_a": a[0], "chamber_b": b[0], "relation": relation, "difference_rms_nm": rms(dx, dy),
                         "uncorrectable_rms_nm": rms(dx - fx, dy - fy)})
    differences = pd.DataFrame(rows)
    differences.to_csv(RESULT_DIR / "chamber_differences.csv", index=False)
    production = (lots.loc[sim["wafer_lot"], "phase"] == "production").to_numpy()
    print(f"Lot {len(lots)}（学習 {(lots['phase'] == 'learning').sum()}）、Wafer {len(sim['wafer_lot'])}、"
          f"計測 {sim['wafer_measured'].sum()}（量産期間 {sim['wafer_measured'][production].sum()}）")
    print(differences.round(2).to_string(index=False))
    tx, ty = sim["true_x"][production], sim["true_y"][production]
    print(f"量産期間の Wafer の RMS（中央値）: {np.median(np.sqrt(np.mean(tx ** 2 + ty ** 2, axis=1))):.2f}nm")
    plot_chambers(geo, chambers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
