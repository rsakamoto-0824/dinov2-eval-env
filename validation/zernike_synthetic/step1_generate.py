"""手順1: 正解ラベル付きの合成 Wafer（既定 1万枚）を作り、画像化の規則が Notebook と同じかを確かめる。

出力
  work/synthetic.npz             measX・measY（Wafer×点）とレイアウト座標
  results/answer_key.csv         1行=1Wafer の正解表（クラス、使ったモードと係数、ノイズ、SNR）
  results/classes.json           正解クラス（モードの組み合わせと符号）
  results/synth_config.json      生成条件
  results/normalization_params.json
  results/figures/01_*.png       クラスごとの Map 例・レイアウト
"""
from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata

from common import (RESULT_DIR, WORK_DIR, SynthConfig, build_operator, fit_normalization, generate_wafers,
                    pixel_centers, render_uint8, save_config)

FIGURE_DIR = RESULT_DIR / "figures"


def check_against_griddata(points: np.ndarray, values: np.ndarray, config: SynthConfig) -> float:
    """補間の重みを使い回す方法と、Notebook と同じ griddata(linear) の結果の差（凸包の中）を返す。"""
    op = build_operator(points, config.image_size, config.wafer_radius_mm, "linear")
    grid_x, grid_y = pixel_centers(config.image_size, config.wafer_radius_mm)
    reference = griddata(points, values, np.column_stack([grid_x.ravel(), grid_y.ravel()]), method="linear")
    mine = op.matrix @ values
    both = op.covered & ~np.isnan(reference)
    return float(np.abs(mine[both] - reference[both]).max())


def main() -> int:
    config = SynthConfig()
    WORK_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    answer_key, meas_x, meas_y, classes, layout = generate_wafers(config)
    points = layout[["Mark_PosX", "Mark_PosY"]].to_numpy()
    print(f"Wafer {len(answer_key)} 枚 / 1 Wafer の点 {len(points)} / Shot {layout['ShotNo'].nunique()} / "
          f"クラス {len(classes)} / meas shape {meas_x.shape}")

    difference = max(check_against_griddata(points, meas_x[i].astype(float), config) for i in range(5))
    print(f"griddata(linear) との最大差: {difference:.2e} nm")
    if difference > 1e-6:
        raise RuntimeError("画像化の補間が Notebook の griddata と一致しません")

    norm = fit_normalization(meas_x, meas_y, config.percentiles)
    np.savez_compressed(WORK_DIR / "synthetic.npz", meas_x=meas_x, meas_y=meas_y, points=points)
    answer_key.to_csv(RESULT_DIR / "answer_key.csv", index=False, encoding="utf-8-sig")
    (RESULT_DIR / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULT_DIR / "normalization_params.json").write_text(json.dumps(norm, indent=2), encoding="utf-8")
    save_config(config, RESULT_DIR / "synth_config.json")
    layout.to_csv(RESULT_DIR / "layout.csv", index=False)

    print("クラスごとの枚数:", answer_key["class_id"].value_counts().sort_index().tolist())
    print("SNR の分布:", answer_key["snr"].describe().round(2).to_dict())
    for item in classes:
        print(f"  C{item['class_id']:02d}: {item['label']}")

    # クラスごとの Map 例（DINOv2 に入る RGB 画像そのもの）
    op = build_operator(points, config.image_size, config.wafer_radius_mm, "linear")
    n_cols = 5
    n_rows = int(np.ceil(len(classes) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 3.3 * n_rows))
    for ax, item in zip(axes.ravel(), classes):
        wafer = int(answer_key.index[answer_key["class_id"] == item["class_id"]][0])
        ax.imshow(render_uint8(op, meas_x[wafer], meas_y[wafer], norm, config.valid_pixel_min))
        ax.set_title(f"C{item['class_id']:02d}: {item['label']}\nSNR={answer_key.loc[wafer, 'snr']:.1f}", fontsize=8)
        ax.axis("off")
    for ax in axes.ravel()[len(classes):]:
        ax.axis("off")
    fig.suptitle("Class examples (DINOv2 input RGB: R=measX, G=measY, B=magnitude)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_class_examples.png", dpi=110)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(points[:, 0], points[:, 1], s=4)
    ax.add_patch(plt.Circle((0, 0), config.wafer_radius_mm, fill=False, color="gray"))
    ax.set(aspect="equal", xlabel="X [mm]", ylabel="Y [mm]", title=f"Layout: {len(points)} marks")
    fig.savefig(FIGURE_DIR / "01_layout.png", dpi=110, bbox_inches="tight")
    return 0


if __name__ == "__main__":
    sys.exit(main())
