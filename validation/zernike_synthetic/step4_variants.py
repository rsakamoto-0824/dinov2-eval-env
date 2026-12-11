"""手順4: 前処理と特徴量の取り方を変えて、ノイズの影響を減らせるかを調べる。

手順3で、DINOv2 の特徴量の第1主成分が Wafer ごとのノイズの大きさとほぼ一致（相関 0.88）し、
UMAP・HDBSCAN がモードの組み合わせではなくノイズの大きさで並んでしまうことが分かった。
そこで次の2つを変えて比べる。

- 画像の平滑化: linear 補間の後に、値のある範囲だけでガウス平滑化（σ = 0, 4, 8, 16 画素。1画素 ≈ 1.34 mm）
- 特徴量の取り方: CLS、patch 平均に加えて、patch token を 4×4 の区画ごとに平均した「位置つき」特徴量
  （16×16 の patch を 4×4 に平均 → 16区画 × 384次元）。Zernike のモードは場所ごとの模様の違いなので、位置を残す

出力: work/features_v2_<variant>.npz、results/variants_*.csv、results/figures/09_*.png
"""
from __future__ import annotations

import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from common import RESULT_DIR, WORK_DIR, SynthConfig, build_operator, mode_names, render_uint8
from step2_extract import BATCH_SIZE, IMAGENET_MEAN, IMAGENET_STD, load_dinov2, select_device
from step3_evaluate import FIGURE_DIR, class_probe, cluster, embed, log, mode_probe, score

SMOOTH_SIGMAS_PX = [0, 4, 8, 16]
PATCH_POOL_GRID = 4
BEST_UMAP_STEP3 = {"n_neighbors": 30, "min_dist": 0.0, "n_components": 10, "metric": "euclidean", "pre_pca": True}
BEST_HDBSCAN_STEP3 = {"min_cluster_size": 100, "min_samples": 1, "cluster_selection_method": "eom"}
UMAP_MINI_GRID = {"n_neighbors": [10, 30, 100], "n_components": [5, 10, 20]}
HDBSCAN_MINI_GRID = {"min_cluster_size": [50, 100, 200, 400], "min_samples": [1, 5, 10, 25],
                     "cluster_selection_method": ["eom", "leaf"]}


class SmoothedWaferDataset(Dataset):
    def __init__(self, meas_x, meas_y, op, norm, valid_min, sigma_px):
        self.meas_x, self.meas_y, self.op, self.norm = meas_x, meas_y, op, norm
        self.valid_min, self.sigma_px = valid_min, sigma_px

    def __len__(self) -> int:
        return len(self.meas_x)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = render_uint8(self.op, self.meas_x[index], self.meas_y[index], self.norm, self.valid_min,
                             self.sigma_px)
        tensor = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)
        return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def extract_variant(sigma_px: float, model, device, config: SynthConfig) -> dict[str, np.ndarray]:
    path = WORK_DIR / f"features_v2_linear_sigma{sigma_px:g}.npz"
    if path.exists():
        return dict(np.load(path))
    data = np.load(WORK_DIR / "synthetic.npz")
    norm = json.loads((RESULT_DIR / "normalization_params.json").read_text())
    op = build_operator(data["points"], config.image_size, config.wafer_radius_mm, "linear")
    loader = DataLoader(SmoothedWaferDataset(data["meas_x"], data["meas_y"], op, norm, config.valid_pixel_min,
                                             sigma_px), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    side = config.image_size // 14
    outputs = {"cls": [], "patch_mean": [], "patch_grid4": []}
    started = time.time()
    with torch.inference_mode():
        for images in loader:
            result = model.forward_features(images.to(device))
            patch = result["x_norm_patchtokens"].float()                       # (B, 256, D)
            grid = patch.reshape(len(patch), side, side, -1).permute(0, 3, 1, 2)  # (B, D, 16, 16)、行0が +Y 側
            pooled = torch.nn.functional.adaptive_avg_pool2d(grid, PATCH_POOL_GRID)  # (B, D, 4, 4)
            outputs["cls"].append(result["x_norm_clstoken"].float().cpu().numpy())
            outputs["patch_mean"].append(patch.mean(dim=1).cpu().numpy())
            outputs["patch_grid4"].append(pooled.flatten(1).cpu().numpy())
    arrays = {k: np.concatenate(v) for k, v in outputs.items()}
    np.savez_compressed(path, **arrays)
    log(f"抽出 σ={sigma_px}: {time.time() - started:.0f}s " + ", ".join(f"{k} {v.shape}" for k, v in arrays.items()))
    return arrays


def noise_correlation(features: np.ndarray, noise_sd: np.ndarray) -> tuple[float, float]:
    scaled = StandardScaler().fit_transform(features)
    pca = PCA(1, random_state=0).fit(scaled)
    first = pca.transform(scaled)[:, 0]
    return float(abs(np.corrcoef(first, noise_sd)[0, 1])), float(pca.explained_variance_ratio_[0])


def main() -> int:
    config = SynthConfig()
    answer = pd.read_csv(RESULT_DIR / "answer_key.csv")
    truth = answer["class_id"].to_numpy()
    names = mode_names(config)
    device = select_device()
    model = load_dinov2("cpu")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model = model.to(device).eval()

    rows, feature_store = [], {}
    for sigma in SMOOTH_SIGMAS_PX:
        arrays = extract_variant(sigma, model, device, config)
        for kind in ("cls", "patch_mean", "patch_grid4"):
            name = f"DINOv2[linear σ{sigma}] {kind}"  # 埋め込みのキャッシュ名にも使う
            # 次元は縮めずにそのまま使う（主成分得点を標準化し直すと、小さな成分まで同じ重みになり結果が崩れるため）
            features = arrays[kind]
            feature_store[name] = features
            probe = mode_probe(features, answer, names)
            separability = class_probe(features, truth)
            separability.pop("_knn_correct")
            correlation, ratio = noise_correlation(features, answer["noise_sd_nm"].to_numpy())
            cluster_row = score(cluster(embed(name, features, BEST_UMAP_STEP3), BEST_HDBSCAN_STEP3), truth)
            rows.append({"features": name, "sigma_px": sigma, "kind": kind, "mean_r2": probe["r2"].mean(),
                         "min_r2": probe["r2"].min(), "mean_auc": probe["auc_presence"].mean(), **separability,
                         "pc1_noise_corr": correlation, "pc1_variance_ratio": ratio, **cluster_row})
            log(f"{name}: R² {probe['r2'].mean():.3f} / kNN {separability['knn10_accuracy']:.3f} / "
                f"PC1とノイズの相関 {correlation:.2f} / ARI {cluster_row['ARI']:.3f} / ノイズ {cluster_row['noise_fraction']:.2f}")
    variants = pd.DataFrame(rows)
    variants.to_csv(RESULT_DIR / "variants_preprocessing.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, metric, title in zip(axes, ["ARI", "knn10_accuracy", "pc1_noise_corr"],
                                 ["ARI (UMAP+HDBSCAN)", "kNN accuracy (5-fold)", "|corr(PC1, noise SD)|"]):
        sns.lineplot(data=variants, x="sigma_px", y=metric, hue="kind", marker="o", ax=ax)
        ax.set(title=title, xlabel="Gaussian smoothing σ [px] (1 px ≈ 1.34 mm)", ylim=(0, 1.02))
    save_path = FIGURE_DIR / "09_preprocessing_variants.png"
    fig.tight_layout()
    fig.savefig(save_path, dpi=110)
    plt.close(fig)

    # ---- 最良の前処理で、UMAP・HDBSCAN をもう一度探す ----
    best_variant = variants.sort_values("ARI", ascending=False).iloc[0]["features"]
    features = feature_store[best_variant]
    log(f"最良の前処理: {best_variant}")
    grid_rows = []
    for n_neighbors in UMAP_MINI_GRID["n_neighbors"]:
        for n_components in UMAP_MINI_GRID["n_components"]:
            umap_params = {**BEST_UMAP_STEP3, "n_neighbors": n_neighbors, "n_components": n_components}
            embedding = embed(best_variant, features, umap_params)
            for method in HDBSCAN_MINI_GRID["cluster_selection_method"]:
                for mcs in HDBSCAN_MINI_GRID["min_cluster_size"]:
                    for ms in HDBSCAN_MINI_GRID["min_samples"]:
                        hdbscan_params = {"min_cluster_size": mcs, "min_samples": ms, "cluster_selection_method": method}
                        grid_rows.append({"features": best_variant, "umap_n_neighbors": n_neighbors,
                                          "umap_n_components": n_components, "hdbscan_min_cluster_size": mcs,
                                          "hdbscan_min_samples": ms, "hdbscan_method": method,
                                          **score(cluster(embedding, hdbscan_params), truth)})
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(RESULT_DIR / "variants_best_grid.csv", index=False)
    best = grid.sort_values("ARI", ascending=False).iloc[0]
    log("最良の組み合わせ: " + best.to_json(force_ascii=False))

    pivot = grid.groupby(["umap_n_neighbors", "umap_n_components"])["ARI"].max().unstack()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.heatmap(pivot, annot=True, fmt=".2f", vmin=0, vmax=1, cmap="viridis", ax=axes[0])
    axes[0].set_title("best ARI over HDBSCAN settings\n(rows: n_neighbors, cols: n_components, min_dist=0)")
    sub = grid[(grid["umap_n_neighbors"] == best["umap_n_neighbors"]) &
               (grid["umap_n_components"] == best["umap_n_components"]) &
               (grid["hdbscan_method"] == best["hdbscan_method"])]
    sns.heatmap(sub.pivot(index="hdbscan_min_samples", columns="hdbscan_min_cluster_size", values="ARI"),
                annot=True, fmt=".2f", vmin=0, vmax=1, cmap="viridis", ax=axes[1])
    axes[1].set_title(f"ARI by HDBSCAN ({best['hdbscan_method']}) at nn={best['umap_n_neighbors']}, "
                      f"nc={best['umap_n_components']}")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "10_best_variant_grid.png", dpi=110)
    plt.close(fig)

    summary = json.loads((RESULT_DIR / "summary.json").read_text(encoding="utf-8"))
    summary["step4_best_variant"] = best_variant
    summary["step4_best"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in best.to_dict().items()}
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
