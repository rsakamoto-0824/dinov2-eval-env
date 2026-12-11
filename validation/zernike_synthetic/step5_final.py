"""手順5: 平滑化をさらに強めた条件（σ = 16, 24, 32 画素）を比べ、最良条件の安定性と SNR ごとの正解率を確かめる。

手順4で、平滑化を強めるほど UMAP・HDBSCAN の答え合わせが良くなった（σ16 で ARI 0.78）。
強めすぎると細かい模様（高次のモード）が消えるため、どこまで強めてよいかを調べる。

出力: results/final_sigma_sweep.csv, final_mode_probe.csv, final_hdbscan_grid.csv, final_stability.csv,
      final_snr_accuracy.csv, final_merged_classes.csv, figures/11_*.png ～ 14_*.png
"""
from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import RESULT_DIR, SynthConfig, mode_names
from step2_extract import load_dinov2, select_device
from step3_evaluate import (FIGURE_DIR, SNR_BINS, STABILITY_SEEDS, class_probe, cluster, embed, log, mode_probe,
                            plot_embedding, score)
from step4_variants import BEST_HDBSCAN_STEP3, BEST_UMAP_STEP3, extract_variant, noise_correlation

SIGMAS_PX = [16, 24, 32]
KINDS = ["cls", "patch_mean"]
HDBSCAN_GRID = {"min_cluster_size": [50, 100, 200, 300], "min_samples": [1, 5, 10, 25],
                "cluster_selection_method": ["eom", "leaf"]}


def main() -> int:
    config = SynthConfig()
    answer = pd.read_csv(RESULT_DIR / "answer_key.csv")
    classes = json.loads((RESULT_DIR / "classes.json").read_text(encoding="utf-8"))
    truth = answer["class_id"].to_numpy()
    names = mode_names(config)
    device = select_device()
    model = load_dinov2("cpu")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model = model.to(device).eval()

    rows, probes, store = [], [], {}
    for sigma in SIGMAS_PX:
        arrays = extract_variant(sigma, model, device, config)
        for kind in KINDS:
            name = f"DINOv2[linear σ{sigma}] {kind}"
            features = arrays[kind]
            store[name] = features
            probe = mode_probe(features, answer, names).assign(features=name, sigma_px=sigma, kind=kind)
            probes.append(probe)
            separability = class_probe(features, truth)
            separability.pop("_knn_correct")
            correlation, _ = noise_correlation(features, answer["noise_sd_nm"].to_numpy())
            result = score(cluster(embed(name, features, BEST_UMAP_STEP3), BEST_HDBSCAN_STEP3), truth)
            rows.append({"features": name, "sigma_px": sigma, "kind": kind, "mean_r2": probe["r2"].mean(),
                         "min_r2": probe["r2"].min(), **separability, "pc1_noise_corr": correlation, **result})
            log(f"{name}: R² {probe['r2'].mean():.3f}（最小 {probe['r2'].min():.3f}）/ kNN "
                f"{separability['knn10_accuracy']:.3f} / ARI {result['ARI']:.3f} / ノイズ {result['noise_fraction']:.2f}")
    sweep = pd.DataFrame(rows)
    sweep.to_csv(RESULT_DIR / "final_sigma_sweep.csv", index=False)
    probe_table = pd.concat(probes)
    probe_table.to_csv(RESULT_DIR / "final_mode_probe.csv", index=False)

    fig, ax = plt.subplots(figsize=(13, 4))
    sns.barplot(data=probe_table[probe_table["kind"] == "cls"], x="mode", y="r2", hue="sigma_px", ax=ax)
    ax.set(title="Coefficient R² per mode (DINOv2 CLS, linear + smoothing)", ylim=(0, 1), xlabel="")
    ax.legend(title="σ [px]")
    fig.savefig(FIGURE_DIR / "11_mode_r2_by_sigma.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    best_name = sweep.sort_values("ARI", ascending=False)["features"].iloc[0]
    features = store[best_name]
    log(f"最良の前処理: {best_name}")

    # HDBSCAN の探索（UMAP は手順3・4で最良だった nn=30, md=0, nc=10）
    embedding = embed(best_name, features, BEST_UMAP_STEP3)
    grid_rows = []
    for method in HDBSCAN_GRID["cluster_selection_method"]:
        for mcs in HDBSCAN_GRID["min_cluster_size"]:
            for ms in HDBSCAN_GRID["min_samples"]:
                params = {"min_cluster_size": mcs, "min_samples": ms, "cluster_selection_method": method}
                grid_rows.append({**{f"hdbscan_{k}": v for k, v in params.items()},
                                  **score(cluster(embedding, params), truth)})
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(RESULT_DIR / "final_hdbscan_grid.csv", index=False)
    best_row = grid.sort_values("ARI", ascending=False).iloc[0]
    best_hdbscan = {"min_cluster_size": int(best_row["hdbscan_min_cluster_size"]),
                    "min_samples": int(best_row["hdbscan_min_samples"]),
                    "cluster_selection_method": best_row["hdbscan_cluster_selection_method"]}
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, method in zip(axes, HDBSCAN_GRID["cluster_selection_method"]):
        part = grid[grid["hdbscan_cluster_selection_method"] == method]
        sns.heatmap(part.pivot(index="hdbscan_min_samples", columns="hdbscan_min_cluster_size", values="ARI"),
                    annot=True, fmt=".2f", vmin=0, vmax=1, cmap="viridis", ax=ax)
        ax.set_title(f"ARI ({method}) — {best_name}")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "12_final_hdbscan_grid.png", dpi=110)
    plt.close(fig)

    # 安定性
    stability_rows, labels_seed0 = [], None
    for seed in STABILITY_SEEDS:
        labels = cluster(embed(best_name, features, BEST_UMAP_STEP3, seed), best_hdbscan)
        stability_rows.append({"seed": seed, **score(labels, truth)})
        if seed == STABILITY_SEEDS[0]:
            labels_seed0 = labels
    stability = pd.DataFrame(stability_rows)
    stability.to_csv(RESULT_DIR / "final_stability.csv", index=False)
    log(f"安定性: ARI {stability['ARI'].mean():.3f} ± {stability['ARI'].std():.3f}")

    # SNR ごとの正解率
    correct = np.zeros(len(truth), dtype=bool)
    majority_of = {}
    for cluster_id in set(labels_seed0) - {-1}:
        members = labels_seed0 == cluster_id
        majority_of[cluster_id] = np.bincount(truth[members]).argmax()
        correct[members] = truth[members] == majority_of[cluster_id]
    snr = pd.DataFrame({"snr_bin": pd.cut(answer["snr"], SNR_BINS, right=False), "correct": correct,
                        "noise": labels_seed0 == -1})
    snr_summary = snr.groupby("snr_bin", observed=True).agg(
        wafers=("correct", "size"), cluster_accuracy=("correct", "mean"), noise_fraction=("noise", "mean")
    ).reset_index()
    snr_summary["snr_bin"] = snr_summary["snr_bin"].astype(str)
    snr_summary.to_csv(RESULT_DIR / "final_snr_accuracy.csv", index=False)
    step3 = pd.read_csv(RESULT_DIR / "snr_accuracy.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(step3["snr_bin"], step3["cluster_accuracy"], marker="o", label="step3 best (no smoothing)")
    ax.plot(snr_summary["snr_bin"], snr_summary["cluster_accuracy"], marker="o", label=f"final: {best_name}")
    ax.plot(snr_summary["snr_bin"], snr_summary["noise_fraction"], marker="o", ls="--", label="final: noise fraction")
    ax.set(xlabel="SNR", ylabel="fraction", ylim=(0, 1.02), title="UMAP+HDBSCAN accuracy by SNR")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.savefig(FIGURE_DIR / "13_final_snr_accuracy.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # 混ざったクラスと、2次元の図
    merged = []
    for cluster_id, majority in majority_of.items():
        counts = np.bincount(truth[labels_seed0 == cluster_id], minlength=len(classes))
        for other in np.flatnonzero(counts):
            if other != majority and counts[other] >= 0.2 * counts[majority]:
                merged.append({"cluster": int(cluster_id), "majority": classes[majority]["label"],
                               "mixed_in": classes[other]["label"], "n_majority": int(counts[majority]),
                               "n_mixed": int(counts[other])})
    pd.DataFrame(merged).to_csv(RESULT_DIR / "final_merged_classes.csv", index=False)
    contingency = pd.crosstab(pd.Series(truth, name="true class"), pd.Series(labels_seed0, name="cluster"))
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(contingency, cmap="Blues", ax=ax)
    ax.set_yticklabels([f"C{c:02d} {classes[c]['label']}" for c in contingency.index], rotation=0, fontsize=7)
    ax.set_title(f"True class vs HDBSCAN cluster (-1 = noise) — {best_name}")
    fig.savefig(FIGURE_DIR / "14_final_contingency.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    embedding_2d = embed(best_name, features, {**BEST_UMAP_STEP3, "n_components": 2})
    plot_embedding(embedding_2d, truth, labels_seed0, f"{best_name}: UMAP 2D", "14_final_umap2d")

    summary = json.loads((RESULT_DIR / "summary.json").read_text(encoding="utf-8"))
    summary["final"] = {"features": best_name, "umap": BEST_UMAP_STEP3, "hdbscan": best_hdbscan,
                        **{k: (v.item() if hasattr(v, "item") else v) for k, v in best_row.items()
                           if not k.startswith("hdbscan_")},
                        "stability_ARI_mean": float(stability["ARI"].mean()),
                        "stability_ARI_sd": float(stability["ARI"].std())}
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("完了: " + json.dumps(summary["final"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
