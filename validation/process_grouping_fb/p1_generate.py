"""手順1: 露光機×成膜×熱処理の Lot の並び（学習期間 360 Lot → 量産期間 720 Lot）を模擬する。

使い方: python p1_generate.py
出力  : work/process.npz, results/lots.csv, results/process_config.json, results/magnitude_summary.csv,
        results/figures/01_process_fields.png
"""
from __future__ import annotations

import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pg_common import (ANNEAL_TOOLS, COMBO_NAMES, COMBOS, DEPOSITION_TOOLS, FIGURE_DIR, RESULT_DIR, WORK_DIR,
                       ProcessConfig, anneal_field, deposition_field, interaction_field, save_config, simulate,
                       true_group)

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["font.family"] = ["Hiragino Sans", "Yu Gothic", "Meiryo", "Noto Sans CJK JP", "DejaVu Sans"]
QUIVER_SCALE_NM = 60.0


def rms(dx, dy) -> float:
    return float(np.sqrt(np.mean(dx ** 2 + dy ** 2)))


def plot_process_fields(geo) -> None:
    """成膜×熱処理 12 通りの歪み（真の値）を矢印で描く。行＝成膜、列＝熱処理。"""
    fig, axes = plt.subplots(len(DEPOSITION_TOOLS), len(ANNEAL_TOOLS), figsize=(10, 13))
    xy = geo.points
    for i, d in enumerate(DEPOSITION_TOOLS):
        for k, h in enumerate(ANNEAL_TOOLS):
            parts = [deposition_field(geo, d), anneal_field(geo, h), interaction_field(geo, d, h)]
            dx, dy = sum(p[0] for p in parts), sum(p[1] for p in parts)
            ax = axes[i, k]
            ax.quiver(xy[:, 0], xy[:, 1], dx, dy, angles="xy", scale=QUIVER_SCALE_NM, width=0.004)
            ax.add_patch(plt.Circle((0, 0), geo.radius, fill=False, lw=0.8, color="gray"))
            ax.set_xlim(-geo.radius * 1.05, geo.radius * 1.05)
            ax.set_ylim(-geo.radius * 1.05, geo.radius * 1.05)
            ax.set_aspect("equal")
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{d}{h}（正解グループ{true_group((d, h))}）RMS {rms(dx, dy):.1f}nm", fontsize=9)
    fig.suptitle("成膜×熱処理の歪み（真の値）。D1≒D2、H1≒H2、D3H3だけ組み合わせの歪みが加わる", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_process_fields.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    config = ProcessConfig()
    for folder in (WORK_DIR, RESULT_DIR, FIGURE_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    sim = simulate(config)
    geo, lots = sim["geo"], sim["lots"]
    np.savez(WORK_DIR / "process.npz", **{k: sim[k] for k in ("true_x", "true_y", "meas_x", "meas_y", "wafer_lot",
                                                               "wafer_measured")})
    lots.to_csv(RESULT_DIR / "lots.csv", index=False)
    geo.layout.to_csv(RESULT_DIR / "layout.csv", index=False)
    geo.shots.to_csv(RESULT_DIR / "shots.csv", index=False)
    save_config(config, RESULT_DIR / "process_config.json")

    # 大きさの目安: 成膜×熱処理の歪み（12通りの平均からの差）、補正できない残り
    fields = {}
    for d, h in COMBOS:
        parts = [deposition_field(geo, d), anneal_field(geo, h), interaction_field(geo, d, h)]
        fields[f"{d}{h}"] = (sum(p[0] for p in parts), sum(p[1] for p in parts))
    mean_x = np.mean([f[0] for f in fields.values()], axis=0)
    mean_y = np.mean([f[1] for f in fields.values()], axis=0)
    rows = []
    for name, (dx, dy) in fields.items():
        coef = geo.to_coef(dx - mean_x, dy - mean_y)
        fx, fy = geo.from_coef(coef)
        rows.append({"combo": name, "true_group": true_group(COMBOS[COMBO_NAMES.index(name)]),
                     "rms_vs_mean_nm": rms(dx - mean_x, dy - mean_y),
                     "uncorrectable_rms_nm": rms(dx - mean_x - fx, dy - mean_y - fy)})
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULT_DIR / "magnitude_summary.csv", index=False)
    production = sim["wafer_lot"] >= (lots["phase"] == "learning").sum()
    print(f"Lot {len(lots)}（学習 {(lots['phase'] == 'learning').sum()}）、Wafer {len(sim['wafer_lot'])}、"
          f"計測 {sim['wafer_measured'].sum()}（量産期間 {sim['wafer_measured'][production].sum()}）")
    print(summary.round(2).to_string(index=False))
    tx, ty = sim["true_x"][production], sim["true_y"][production]
    print(f"量産期間の Wafer の RMS（中央値）: {np.median(np.sqrt(np.mean(tx ** 2 + ty ** 2, axis=1))):.2f}nm")
    plot_process_fields(geo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
