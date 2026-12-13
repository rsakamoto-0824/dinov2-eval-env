"""手順1: ショット4点計測を想定した合成 Wafer を作り、画像化の例を図にする。

使い方: python s1_generate.py
出力  : work/shot4.npz, results/answer_key.csv, results/layout.csv, results/normalization.json,
        results/shot4_config.json, results/generation_summary.csv, results/figures/01_*.png
"""
from __future__ import annotations

import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shot4_common import (ANOMALY_LABELS, ANOMALY_TYPES, FIGURE_DIR, RESULT_DIR, WORK_DIR, Shot4Config, ViewRenderer,
                          fit_view_norms, generate, save_config)

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["font.family"] = ["Hiragino Sans", "Yu Gothic", "Meiryo", "Noto Sans CJK JP", "DejaVu Sans"]
EXAMPLE_SIGMA_PX = 0
EXAMPLE_ANOMALIES = ["none", "local_shot_intrafield", "single_mark_offset", "intrafield_global", "scratch"]


def plot_views(data: dict, renderer: ViewRenderer, answer, config: Shot4Config) -> None:
    """異常の種類ごとに1枚ずつ、A（1枚）・B（4枚）・C（2枚）の画像を並べる。"""
    titles = ["A まとめる", "B マーク1", "B マーク2", "B マーク3", "B マーク4", "C Shot中心のずれ", "C Shot内の倍率・回転"]
    fig, axes = plt.subplots(len(EXAMPLE_ANOMALIES), 7, figsize=(17, 2.7 * len(EXAMPLE_ANOMALIES)))
    for row, kind in enumerate(EXAMPLE_ANOMALIES):
        part = answer[answer["anomaly_type"] == kind]
        wafer = part.sort_values("anomaly_amp_nm").index[-1] if kind != "none" else part.index[0]
        x, y = data["meas_x"][wafer], data["meas_y"][wafer]
        images = sum((renderer.images(v, x, y, EXAMPLE_SIGMA_PX) for v in "ABC"), [])
        for col, (ax, image) in enumerate(zip(axes[row], images)):
            ax.imshow(image)
            ax.set_xticks([]), ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=10)
        axes[row, 0].set_ylabel(f"{ANOMALY_LABELS[kind]}\nグループ{answer.at[wafer, 'group']}", fontsize=10)
    fig.suptitle("画像化の例（赤=Xのずれ、緑=Yのずれ、青=大きさ。Cの右は 赤=倍率、緑=回転、青=直交度）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_views.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_groups(data: dict, renderer: ViewRenderer, answer, config: Shot4Config) -> None:
    """8 グループの正常な Wafer を、A の画像と C の Shot内の画像で並べる（上下の段で Shot成分だけが違う）。"""
    n_wk, n_sk = config.n_groups_wafer, config.n_groups_shot
    fig, axes = plt.subplots(2 * n_sk, n_wk, figsize=(3.0 * n_wk, 3.0 * 2 * n_sk))
    for g in range(n_wk * n_sk):
        wk, sk = divmod(g, n_sk)
        wafer = answer[(answer["group"] == g) & (answer["anomaly_type"] == "none")].index[0]
        x, y = data["meas_x"][wafer], data["meas_y"][wafer]
        for k, image in enumerate([renderer.images("A", x, y, 8)[0], renderer.images("C", x, y, 8)[1]]):
            ax = axes[2 * sk + k, wk]
            ax.imshow(image)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"グループ{g}（Wafer形{wk}・Shot形{sk}）" + ("" if k == 0 else "\nC Shot内"), fontsize=9)
    fig.suptitle("正常な Wafer の8グループ（列＝Wafer成分の形、段＝Shot成分の形。σ8で平滑化）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_groups.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    config = Shot4Config()
    for folder in (WORK_DIR, RESULT_DIR, FIGURE_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    data = generate(config)
    answer, layout, shots = data["answer"], data["layout"], data["shots"]
    np.savez(WORK_DIR / "shot4.npz", meas_x=data["meas_x"], meas_y=data["meas_y"], shot_x=data["shot_x"],
             shot_y=data["shot_y"], anomaly_x=data["anomaly_x"], anomaly_y=data["anomaly_y"],
             shot_index=data["shot_index"])
    answer.to_csv(RESULT_DIR / "answer_key.csv", index=False)
    layout.to_csv(RESULT_DIR / "layout.csv", index=False)
    shots.to_csv(RESULT_DIR / "shots.csv", index=False)
    save_config(config, RESULT_DIR / "shot4_config.json")

    normal = answer["anomaly_type"].to_numpy() == "none"
    norms = fit_view_norms(data["meas_x"][normal], data["meas_y"][normal], layout, shots, data["shot_index"],
                           config.base.percentiles)
    (RESULT_DIR / "normalization.json").write_text(json.dumps(norms, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = answer.groupby("anomaly_type").agg(
        n=("wafer_uid", "size"), wafer_rms_nm=("wafer_rms_nm", "median"), shot_rms_nm=("shot_rms_nm", "median"),
        anomaly_rms_nm=("anomaly_rms_nm", "median"), noise_sd_nm=("noise_sd_nm", "median"))
    summary = summary.reindex(ANOMALY_TYPES)
    summary.insert(0, "label", [ANOMALY_LABELS[k] for k in summary.index])
    summary.to_csv(RESULT_DIR / "generation_summary.csv")
    print(f"Wafer数 {len(answer)}、計測点 {len(layout)}（Shot {len(shots)}）")
    print(summary.round(2).to_string())

    renderer = ViewRenderer(layout, shots, data["shot_index"], norms, config)
    plot_views(data, renderer, answer, config)
    plot_groups(data, renderer, answer, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
