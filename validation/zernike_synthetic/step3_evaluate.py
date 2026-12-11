"""手順3: 特徴量の答え合わせと、UMAP・HDBSCAN のハイパーパラメータ評価。

1. モードごとの抽出力: 特徴量から各モードの係数を線形回帰で当てる（R²）、有無を見分ける（AUC）
2. クラスの分離しやすさ: k近傍法・ロジスティック回帰の正解率（交差検証）
3. 表現の比較: DINOv2（補間3方式×特徴量3種）、Zernike 係数を直接当てはめた値、縮小画像の画素
4. UMAP の格子探索（n_neighbors × min_dist × n_components、前処理の PCA・距離）
5. HDBSCAN の格子探索（min_cluster_size × min_samples × 選び方）
6. 乱数による安定性、SNR ごとの正解率、取り違えやすいクラス

答え合わせの指標: ARI（調整ランド指数）、NMI、ノイズ率、クラスタ数、
多数決の正解率（各クラスタを多数を占める正解クラスに対応させ、ノイズは不正解とする）
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import RESULT_DIR, WORK_DIR, SynthConfig, fringe_zernike, mode_names

FIGURE_DIR = RESULT_DIR / "figures"
# 図の日本語（特徴量の名前）が「□」にならないよう、Mac・Windows の日本語フォントを順に探す
JAPANESE_FONTS = ["Hiragino Sans", "Yu Gothic", "Meiryo", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["font.family"] = JAPANESE_FONTS
plt.rcParams["axes.unicode_minus"] = False
CACHE_DIR = WORK_DIR / "embeddings"
SEED = 0
N_FOLDS = 5
PRE_PCA_COMPONENTS = 50
ZERNIKE_FIT_TERMS = list(range(1, 17))  # 比較用: Z1～Z16 を X・Y それぞれに当てはめる
DEFAULT_UMAP = {"n_neighbors": 30, "min_dist": 0.0, "n_components": 10, "metric": "euclidean", "pre_pca": True}
DEFAULT_HDBSCAN = {"min_cluster_size": 100, "min_samples": 10, "cluster_selection_method": "eom"}
UMAP_GRID = {"n_neighbors": [10, 30, 100, 200], "min_dist": [0.0, 0.1, 0.5], "n_components": [2, 10]}
HDBSCAN_GRID = {"min_cluster_size": [25, 50, 100, 200, 400], "min_samples": [1, 5, 10, 25, None],
                "cluster_selection_method": ["eom", "leaf"]}
STABILITY_SEEDS = [0, 1, 2, 3, 4]
SNR_BINS = [0, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, np.inf]

warnings.filterwarnings("ignore", message=".*n_jobs value.*")
warnings.filterwarnings("ignore", category=FutureWarning)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------------------
# 特徴量の用意
# ---------------------------------------------------------------------------
def zernike_fit_features(config: SynthConfig) -> np.ndarray:
    data = np.load(WORK_DIR / "synthetic.npz")
    points = data["points"] / config.wafer_radius_mm
    basis = np.stack([fringe_zernike(j, points[:, 0], points[:, 1]) for j in ZERNIKE_FIT_TERMS], axis=1)
    pseudo_inverse = np.linalg.pinv(basis)  # 最小二乗の当てはめ
    return np.hstack([data["meas_x"] @ pseudo_inverse.T, data["meas_y"] @ pseudo_inverse.T])


def load_feature_sets(config: SynthConfig) -> dict[str, np.ndarray]:
    sets: dict[str, np.ndarray] = {}
    for method in ("linear", "nearest", "none"):
        path = WORK_DIR / f"features_{method}.npz"
        if not path.exists():
            log(f"注意: {path.name} がないため {method} を飛ばします")
            continue
        data = np.load(path)
        sets[f"DINOv2[{method}] cls"] = data["cls"]
        sets[f"DINOv2[{method}] patch_mean"] = data["patch_mean"]
        sets[f"DINOv2[{method}] cls+patch_mean"] = np.hstack([data["cls"], data["patch_mean"]])
        if method == "linear":
            small = data["small_image"].reshape(len(data["small_image"]), -1).astype(np.float32) / 255
            sets["比較: 縮小画像の画素(PCA50)"] = PCA(PRE_PCA_COMPONENTS, random_state=SEED).fit_transform(small)
    sets["比較: Zernike係数の当てはめ"] = zernike_fit_features(config)
    return sets


# ---------------------------------------------------------------------------
# 1・2. 抽出力と分離しやすさ
# ---------------------------------------------------------------------------
def mode_probe(features: np.ndarray, answer: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    targets = answer[[f"coef_{n}" for n in names]].to_numpy()
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(features, answer["class_id"])
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    predicted = cross_val_predict(model, features, targets, cv=list(folds))
    rows = []
    for m, name in enumerate(names):
        present = answer[f"present_{name}"].to_numpy()
        rows.append({"mode": name, "r2": r2_score(targets[:, m], predicted[:, m]),
                     "auc_presence": roc_auc_score(present, np.abs(predicted[:, m]))})
    return pd.DataFrame(rows)


def class_probe(features: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(features, labels))
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10))
    knn_pred = cross_val_predict(knn, features, labels, cv=folds)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
    logistic_pred = cross_val_predict(logistic, features, labels, cv=folds)
    return {"knn10_accuracy": float((knn_pred == labels).mean()),
            "logistic_accuracy": float((logistic_pred == labels).mean()),
            "_knn_correct": knn_pred == labels}


# ---------------------------------------------------------------------------
# 3～5. UMAP と HDBSCAN
# ---------------------------------------------------------------------------
def prepare(features: np.ndarray, pre_pca: bool) -> np.ndarray:
    scaled = StandardScaler().fit_transform(features)
    if pre_pca and scaled.shape[1] > PRE_PCA_COMPONENTS:
        return PCA(PRE_PCA_COMPONENTS, random_state=SEED).fit_transform(scaled)
    return scaled


def embed(name: str, features: np.ndarray, params: dict, seed: int = SEED) -> np.ndarray:
    key = (f"{name}|nn{params['n_neighbors']}|md{params['min_dist']}|nc{params['n_components']}|"
           f"{params['metric']}|pca{params['pre_pca']}|seed{seed}")
    path = CACHE_DIR / (str(abs(hash_text(key))) + ".npy")
    if path.exists():
        return np.load(path)
    started = time.time()
    reducer = umap.UMAP(n_neighbors=params["n_neighbors"], min_dist=params["min_dist"],
                        n_components=params["n_components"], metric=params["metric"], random_state=seed)
    embedding = reducer.fit_transform(prepare(features, params["pre_pca"])).astype(np.float32)
    np.save(path, embedding)
    log(f"  UMAP {key}  {time.time() - started:.0f}s")
    return embedding


def hash_text(text: str) -> int:
    # Python の hash() は実行ごとに変わるため、キャッシュ名には固定のハッシュを使う
    import hashlib
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:15], 16)


def cluster(embedding: np.ndarray, params: dict) -> np.ndarray:
    return HDBSCAN(min_cluster_size=params["min_cluster_size"], min_samples=params["min_samples"],
                   cluster_selection_method=params["cluster_selection_method"]).fit_predict(embedding)


def score(labels: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    noise = labels == -1
    # ノイズ（-1）は1つずつ別のクラスタとみなし、ARI を甘くしない
    labels_for_ari = labels.copy()
    labels_for_ari[noise] = labels.max() + 1 + np.arange(noise.sum())
    correct = np.zeros(len(labels), dtype=bool)
    majority_classes = set()
    for cluster_id in set(labels) - {-1}:
        members = labels == cluster_id
        majority = np.bincount(truth[members]).argmax()
        majority_classes.add(int(majority))
        correct[members] = truth[members] == majority
    return {
        "ARI": adjusted_rand_score(truth, labels_for_ari),
        "ARI_non_noise": adjusted_rand_score(truth[~noise], labels[~noise]) if (~noise).sum() > 1 else np.nan,
        "NMI": normalized_mutual_info_score(truth, labels_for_ari),
        "majority_accuracy": float(correct.mean()),
        "noise_fraction": float(noise.mean()),
        "n_clusters": int(len(set(labels) - {-1})),
        "classes_found": len(majority_classes),
    }


def run(name: str, features: np.ndarray, truth: np.ndarray, umap_params: dict, hdbscan_params: dict,
        seed: int = SEED) -> tuple[dict, np.ndarray]:
    embedding = embed(name, features, umap_params, seed)
    labels = cluster(embedding, hdbscan_params)
    row = {"features": name, **{f"umap_{k}": v for k, v in umap_params.items()},
           **{f"hdbscan_{k}": v for k, v in hdbscan_params.items()}, "seed": seed, **score(labels, truth)}
    return row, labels


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_probe(probe: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    for ax, metric, title in zip(axes, ["r2", "auc_presence"], ["Coefficient R² (Ridge, 5-fold CV)",
                                                                "Presence AUC from |predicted coef|"]):
        sns.barplot(data=probe, x="mode", y=metric, hue="features", ax=ax)
        ax.set(title=title, xlabel="", ylim=(0 if metric == "r2" else 0.5, 1.0))
        ax.tick_params(axis="x", rotation=60)
        ax.legend(fontsize=7)
    save(fig, "03_mode_probe")


def plot_embedding(embedding: np.ndarray, truth: np.ndarray, labels: np.ndarray, title: str, name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    palette = plt.get_cmap("tab20")
    for class_id in np.unique(truth):
        members = truth == class_id
        axes[0].scatter(*embedding[members, :2].T, s=2, color=palette(class_id % 20), label=f"C{class_id:02d}")
    axes[0].set_title(f"{title}\ncolor = true class")
    axes[0].legend(markerscale=5, fontsize=6, ncol=2, loc="best")
    noise = labels == -1
    axes[1].scatter(*embedding[noise, :2].T, s=2, color="lightgray", label="noise")
    for cluster_id in sorted(set(labels) - {-1}):
        members = labels == cluster_id
        axes[1].scatter(*embedding[members, :2].T, s=2, color=palette(cluster_id % 20))
    axes[1].set_title("color = HDBSCAN cluster (gray = noise)")
    for ax in axes:
        ax.set(xticks=[], yticks=[])
    save(fig, name)


def main() -> int:
    config = SynthConfig()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    answer = pd.read_csv(RESULT_DIR / "answer_key.csv")
    classes = json.loads((RESULT_DIR / "classes.json").read_text(encoding="utf-8"))
    truth = answer["class_id"].to_numpy()
    names = mode_names(config)
    feature_sets = load_feature_sets(config)
    log("特徴量: " + ", ".join(f"{k} {v.shape}" for k, v in feature_sets.items()))
    summary: dict = {"n_wafers": len(answer), "n_classes": len(classes)}

    # ---- 1・2. モードごとの抽出力とクラスの分離しやすさ ----
    probe_rows, separability_rows, knn_correct = [], [], {}
    for name, features in feature_sets.items():
        probe = mode_probe(features, answer, names).assign(features=name)
        probe_rows.append(probe)
        separability = class_probe(features, truth)
        knn_correct[name] = separability.pop("_knn_correct")
        separability_rows.append({"features": name, "dim": features.shape[1],
                                  "mean_r2": probe["r2"].mean(), "min_r2": probe["r2"].min(),
                                  "mean_auc": probe["auc_presence"].mean(), "min_auc": probe["auc_presence"].min(),
                                  **separability})
        log(f"抽出力 {name}: R² 平均 {probe['r2'].mean():.3f} / AUC 平均 {probe['auc_presence'].mean():.3f} / "
            f"kNN {separability['knn10_accuracy']:.3f} / ロジスティック {separability['logistic_accuracy']:.3f}")
    probe_table = pd.concat(probe_rows)
    probe_table.to_csv(RESULT_DIR / "mode_probe.csv", index=False)
    separability_table = pd.DataFrame(separability_rows)
    separability_table.to_csv(RESULT_DIR / "separability.csv", index=False)
    plot_probe(probe_table[probe_table["features"].isin(
        ["DINOv2[linear] cls", "DINOv2[linear] cls+patch_mean", "DINOv2[none] cls",
         "比較: 縮小画像の画素(PCA50)", "比較: Zernike係数の当てはめ"])])

    # ---- 3. 表現の比較（UMAP・HDBSCAN は既定値） ----
    representation_rows = []
    for name, features in feature_sets.items():
        row, _ = run(name, features, truth, DEFAULT_UMAP, DEFAULT_HDBSCAN)
        representation_rows.append(row)
        log(f"表現 {name}: ARI {row['ARI']:.3f} / ノイズ {row['noise_fraction']:.2f} / クラスタ {row['n_clusters']}")
    representation = pd.DataFrame(representation_rows)
    representation.to_csv(RESULT_DIR / "representation_comparison.csv", index=False)
    dino_rows = representation[representation["features"].str.startswith("DINOv2")]
    best_feature = dino_rows.sort_values("ARI", ascending=False)["features"].iloc[0]
    features = feature_sets[best_feature]
    summary["best_dinov2_feature"] = best_feature
    log(f"以降の探索に使う DINOv2 特徴量: {best_feature}")

    # ---- 4. UMAP の格子探索 ----
    umap_rows = []
    for n_components in UMAP_GRID["n_components"]:
        for n_neighbors in UMAP_GRID["n_neighbors"]:
            for min_dist in UMAP_GRID["min_dist"]:
                params = {**DEFAULT_UMAP, "n_neighbors": n_neighbors, "min_dist": min_dist,
                          "n_components": n_components}
                row, _ = run(best_feature, features, truth, params, DEFAULT_HDBSCAN)
                umap_rows.append(row)
    for variant in ({"pre_pca": False}, {"metric": "cosine"}):
        row, _ = run(best_feature, features, truth, {**DEFAULT_UMAP, **variant}, DEFAULT_HDBSCAN)
        umap_rows.append(row)
    umap_table = pd.DataFrame(umap_rows)
    umap_table.to_csv(RESULT_DIR / "umap_grid.csv", index=False)
    grid_only = umap_table[(umap_table["umap_metric"] == "euclidean") & umap_table["umap_pre_pca"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, n_components in zip(axes, UMAP_GRID["n_components"]):
        pivot = grid_only[grid_only["umap_n_components"] == n_components].pivot(
            index="umap_min_dist", columns="umap_n_neighbors", values="ARI")
        sns.heatmap(pivot, annot=True, fmt=".2f", vmin=0, vmax=1, cmap="viridis", ax=ax)
        ax.set_title(f"ARI  (UMAP n_components={n_components}, HDBSCAN default)")
    save(fig, "05_umap_grid")

    # ---- 5. HDBSCAN の格子探索（ARI 上位の UMAP 2条件と、2次元で最良の条件） ----
    top_umap = grid_only.sort_values("ARI", ascending=False)
    picked = pd.concat([top_umap.head(2), top_umap[top_umap["umap_n_components"] == 2].head(1)])
    candidates = picked.drop_duplicates(subset=["umap_n_neighbors", "umap_min_dist", "umap_n_components"]
                                        ).to_dict("records")
    hdbscan_rows = []
    for record in candidates:
        params = {k.removeprefix("umap_"): record[k] for k in record if k.startswith("umap_")}
        embedding = embed(best_feature, features, params)
        for method in HDBSCAN_GRID["cluster_selection_method"]:
            for min_cluster_size in HDBSCAN_GRID["min_cluster_size"]:
                for min_samples in HDBSCAN_GRID["min_samples"]:
                    hdbscan_params = {"min_cluster_size": min_cluster_size, "min_samples": min_samples,
                                      "cluster_selection_method": method}
                    labels = cluster(embedding, hdbscan_params)
                    hdbscan_rows.append({"features": best_feature, **{f"umap_{k}": v for k, v in params.items()},
                                         **{f"hdbscan_{k}": v for k, v in hdbscan_params.items()},
                                         **score(labels, truth)})
        log(f"HDBSCAN 格子探索 済: UMAP {params}")
    hdbscan_table = pd.DataFrame(hdbscan_rows)
    hdbscan_table["hdbscan_min_samples"] = hdbscan_table["hdbscan_min_samples"].fillna(-1).astype(int)
    hdbscan_table.to_csv(RESULT_DIR / "hdbscan_grid.csv", index=False)
    best = hdbscan_table.sort_values("ARI", ascending=False).iloc[0]
    best_umap = {k.removeprefix("umap_"): best[k] for k in best.index if k.startswith("umap_")}
    best_umap = {k: (bool(v) if k == "pre_pca" else int(v) if k in ("n_neighbors", "n_components") else
                     float(v) if k == "min_dist" else v) for k, v in best_umap.items()}
    best_hdbscan = {"min_cluster_size": int(best["hdbscan_min_cluster_size"]),
                    "min_samples": None if best["hdbscan_min_samples"] == -1 else int(best["hdbscan_min_samples"]),
                    "cluster_selection_method": best["hdbscan_cluster_selection_method"]}
    summary["best_umap"], summary["best_hdbscan"] = best_umap, best_hdbscan
    log(f"最良: UMAP {best_umap} / HDBSCAN {best_hdbscan} / ARI {best['ARI']:.3f}")

    first = {k.removeprefix("umap_"): candidates[0][k] for k in candidates[0] if k.startswith("umap_")}
    sub = hdbscan_table[(hdbscan_table["umap_n_neighbors"] == first["n_neighbors"]) &
                        (hdbscan_table["umap_min_dist"] == first["min_dist"]) &
                        (hdbscan_table["umap_n_components"] == first["n_components"])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for col, method in enumerate(HDBSCAN_GRID["cluster_selection_method"]):
        part = sub[sub["hdbscan_cluster_selection_method"] == method]
        for row, (metric, cmap) in enumerate([("ARI", "viridis"), ("noise_fraction", "magma_r")]):
            pivot = part.pivot(index="hdbscan_min_samples", columns="hdbscan_min_cluster_size", values=metric)
            pivot.index = ["=mcs" if i == -1 else str(i) for i in pivot.index]
            sns.heatmap(pivot, annot=True, fmt=".2f", vmin=0, vmax=1, cmap=cmap, ax=axes[row, col])
            axes[row, col].set_title(f"{metric}  ({method})")
    fig.suptitle(f"HDBSCAN grid on UMAP nn={first['n_neighbors']} md={first['min_dist']} nc={first['n_components']}")
    fig.tight_layout()
    save(fig, "06_hdbscan_grid")

    # ---- 比較対象にも同じ最良条件を当てる ----
    final_rows = []
    for name in feature_sets:
        row, _ = run(name, feature_sets[name], truth, best_umap, best_hdbscan)
        final_rows.append(row)
    final_table = pd.DataFrame(final_rows)
    final_table.to_csv(RESULT_DIR / "best_params_all_features.csv", index=False)

    # ---- 6. 安定性（UMAP の乱数） ----
    stability_rows = []
    for seed in STABILITY_SEEDS:
        row, labels = run(best_feature, features, truth, best_umap, best_hdbscan, seed=seed)
        stability_rows.append(row)
        if seed == SEED:
            best_labels = labels
    stability = pd.DataFrame(stability_rows)
    stability.to_csv(RESULT_DIR / "stability.csv", index=False)
    summary["stability_ARI_mean"] = float(stability["ARI"].mean())
    summary["stability_ARI_sd"] = float(stability["ARI"].std())

    # ---- SNR ごとの正解率 ----
    correct = np.zeros(len(truth), dtype=bool)
    majority_of = {}
    for cluster_id in set(best_labels) - {-1}:
        members = best_labels == cluster_id
        majority_of[cluster_id] = np.bincount(truth[members]).argmax()
        correct[members] = truth[members] == majority_of[cluster_id]
    snr_bin = pd.cut(answer["snr"], SNR_BINS, right=False)
    snr_table = pd.DataFrame({"snr_bin": snr_bin, "cluster_correct": correct, "noise": best_labels == -1,
                              "knn_correct_dino": knn_correct[best_feature],
                              "knn_correct_zernike": knn_correct["比較: Zernike係数の当てはめ"]})
    snr_summary = snr_table.groupby("snr_bin", observed=True).agg(
        wafers=("cluster_correct", "size"), cluster_accuracy=("cluster_correct", "mean"),
        noise_fraction=("noise", "mean"), knn_accuracy_dino=("knn_correct_dino", "mean"),
        knn_accuracy_zernike=("knn_correct_zernike", "mean")).reset_index()
    snr_summary["snr_bin"] = snr_summary["snr_bin"].astype(str)
    snr_summary.to_csv(RESULT_DIR / "snr_accuracy.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    for column, label in [("cluster_accuracy", "UMAP+HDBSCAN (DINOv2)"), ("knn_accuracy_dino", "kNN (DINOv2)"),
                          ("knn_accuracy_zernike", "kNN (Zernike fit)"), ("noise_fraction", "HDBSCAN noise")]:
        ax.plot(snr_summary["snr_bin"], snr_summary[column], marker="o", label=label)
    ax.set(xlabel="SNR = class signal RMS / noise SD", ylabel="fraction", ylim=(0, 1.02), title="Accuracy by SNR")
    ax.legend()
    ax.tick_params(axis="x", rotation=30)
    save(fig, "07_snr_accuracy")

    # ---- 取り違えやすいクラス ----
    contingency = pd.crosstab(pd.Series(truth, name="true class"), pd.Series(best_labels, name="cluster"))
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(contingency, cmap="Blues", ax=ax, cbar_kws={"label": "wafers"})
    ax.set_yticklabels([f"C{c:02d} {classes[c]['label']}" for c in contingency.index], rotation=0, fontsize=7)
    ax.set_title("True class vs HDBSCAN cluster (-1 = noise)")
    save(fig, "08_contingency")
    merged = []
    for cluster_id, majority in majority_of.items():
        members = truth[best_labels == cluster_id]
        counts = np.bincount(members, minlength=len(classes))
        for other in np.flatnonzero(counts):
            if other != majority and counts[other] >= 0.2 * counts[majority]:
                merged.append({"cluster": cluster_id, "majority": classes[majority]["label"],
                               "mixed_in": classes[other]["label"], "n_majority": int(counts[majority]),
                               "n_mixed": int(counts[other])})
    pd.DataFrame(merged).to_csv(RESULT_DIR / "merged_classes.csv", index=False)

    # ---- 2次元の図 ----
    params_2d = {**best_umap, "n_components": 2, "min_dist": 0.0}
    embedding_2d = embed(best_feature, features, params_2d)
    plot_embedding(embedding_2d, truth, best_labels, f"{best_feature}: UMAP 2D (labels from best config)",
                   "04_umap2d_dinov2")
    zernike_name = "比較: Zernike係数の当てはめ"
    _, zernike_labels = run(zernike_name, feature_sets[zernike_name], truth, best_umap, best_hdbscan)
    plot_embedding(embed(zernike_name, feature_sets[zernike_name], params_2d), truth, zernike_labels,
                   "Zernike fit coefficients: UMAP 2D", "04_umap2d_zernike_fit")

    summary.update({
        "best_ARI": float(best["ARI"]), "best_NMI": float(best["NMI"]),
        "best_majority_accuracy": float(best["majority_accuracy"]), "best_noise_fraction": float(best["noise_fraction"]),
        "best_n_clusters": int(best["n_clusters"]), "best_classes_found": int(best["classes_found"]),
    })
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("完了: " + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
