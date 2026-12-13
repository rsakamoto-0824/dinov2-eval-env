"""手順1: 量産想定の合成 Wafer（1万枚）と正解表を作る。

出力: work/mixed.npz（測定値・異常だけの成分・Zernike 残差）、results/answer_key.csv、normalization_*.json、
      mixed_config.json、figures/01_examples.png
"""
from __future__ import annotations

import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mixed_common import (ANOMALY_LABELS, ANOMALY_TYPES, FIGURE_DIR, RESULT_DIR, WORK_DIR, MixedConfig,
                          build_operator, fit_normalization, generate, render_uint8, save_config, zernike_residual)

JAPANESE_FONTS = ["Hiragino Sans", "Yu Gothic", "Meiryo", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["font.family"] = JAPANESE_FONTS
plt.rcParams["axes.unicode_minus"] = False
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # 無いフォントの警告を出さない
EXAMPLE_SIGMA_PX = 8
EXAMPLES_PER_TYPE = 2


def plot_examples(data: dict, residual_x, residual_y, norms: dict, config: MixedConfig) -> None:
    op = build_operator(data["points"], config.base.image_size, config.base.wafer_radius_mm, "linear")
    answer = data["answer"]
    rng = np.random.default_rng(0)
    columns = ["測定値の画像", "異常傾向だけ", "Zernike を引いた残差の画像"]
    fig, axes = plt.subplots(len(ANOMALY_TYPES), len(columns) * EXAMPLES_PER_TYPE,
                             figsize=(2.2 * len(columns) * EXAMPLES_PER_TYPE, 2.3 * len(ANOMALY_TYPES)))
    anomaly_norm = fit_normalization(data["anomaly_x"][answer.anomaly_type != "none"],
                                     data["anomaly_y"][answer.anomaly_type != "none"], (1.0, 99.0))
    for row, kind in enumerate(ANOMALY_TYPES):
        picks = rng.choice(np.flatnonzero(answer.anomaly_type == kind), EXAMPLES_PER_TYPE, replace=False)
        for k, wafer in enumerate(picks):
            images = [
                render_uint8(op, data["meas_x"][wafer], data["meas_y"][wafer], norms["raw"],
                             config.base.valid_pixel_min, EXAMPLE_SIGMA_PX),
                render_uint8(op, data["anomaly_x"][wafer], data["anomaly_y"][wafer], anomaly_norm,
                             config.base.valid_pixel_min, 0),
                render_uint8(op, residual_x[wafer], residual_y[wafer], norms["residual"],
                             config.base.valid_pixel_min, EXAMPLE_SIGMA_PX),
            ]
            for c, image in enumerate(images):
                ax = axes[row, k * len(columns) + c]
                ax.imshow(image)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(columns[c], fontsize=9)
                if c == 0:
                    ax.set_xlabel(f"{answer.n_modes_mixed[wafer]}モード混合 / 異常{answer.anomaly_amp_nm[wafer]:.1f}nm",
                                  fontsize=8)
        axes[row, 0].set_ylabel(ANOMALY_LABELS[kind], fontsize=11)
    fig.suptitle(f"合成 Wafer の例（色は R=X, G=Y, B=大きさ。測定値と残差は σ {EXAMPLE_SIGMA_PX} 画素で平滑化）", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_examples.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    WORK_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    config = MixedConfig()
    data = generate(config)
    residual_x = zernike_residual(data["meas_x"].astype(np.float64), data["points"], config).astype(np.float32)
    residual_y = zernike_residual(data["meas_y"].astype(np.float64), data["points"], config).astype(np.float32)
    norms = {"raw": fit_normalization(data["meas_x"], data["meas_y"], config.base.percentiles),
             "residual": fit_normalization(residual_x, residual_y, config.base.percentiles)}
    np.savez_compressed(WORK_DIR / "mixed.npz", points=data["points"], meas_x=data["meas_x"], meas_y=data["meas_y"],
                        anomaly_x=data["anomaly_x"], anomaly_y=data["anomaly_y"],
                        residual_x=residual_x, residual_y=residual_y)
    data["answer"].to_csv(RESULT_DIR / "answer_key.csv", index=False)
    data["layout"].to_csv(RESULT_DIR / "layout.csv", index=False)
    for name, norm in norms.items():
        (RESULT_DIR / f"normalization_{name}.json").write_text(json.dumps(norm, indent=2), encoding="utf-8")
    save_config(config, RESULT_DIR / "mixed_config.json")
    plot_examples(data, residual_x, residual_y, norms, config)

    answer = data["answer"]
    print(answer.groupby("anomaly_label", sort=False).agg(
        枚数=("wafer_uid", "size"), 異常RMS=("anomaly_rms_nm", "median"),
        Zernike_RMS=("zernike_rms_nm", "median"), 比=("anomaly_to_zernike", "median")).round(2).to_string())
    print("混ぜたモード数:", answer.n_modes_mixed.value_counts().sort_index().to_dict())
    print("最大モードの占める割合（中央値）:", round(answer.dominant_share.median(), 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
