"""手順3: 画像化 A（まとめる）・B（マークごと）・C（Shot成分に分解）を、2つの目的で比べる。

  1. グループ分け（正常な Wafer 4,000枚・8グループ）
     - 近い Wafer 10枚のうち同じグループの割合（近傍の一致率）。Wafer成分の形・Shot成分の形ごとにも数える
     - k-means（k=8）と UMAP＋HDBSCAN の ARI（正解のグループとの一致度。1が完全一致、0が偶然と同じ）
     - 参考: 正解を使って学習した判定の正解率（特徴量に情報が残っているかの上限）
  2. 異常検知（正解を使わない）
     - 正常な Wafer の半分を「基準」にし、残りの正常と異常を、基準の近い10枚までの平均距離で採点する
     - 異常の種類ごとの AUC と、正常の誤報を 1% にしたときの検出率。半分を入れ替えて2回の平均

使い方: python s3_evaluate.py
出力  : results/*.csv, results/summary.json, results/figures/02_*.png ～ 06_*.png
"""
from __future__ import annotations

import json
import logging
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from shot4_common import (ANOMALY_LABELS, ANOMALY_TYPES, FIGURE_DIR, RESULT_DIR, SHOT_ANOMALIES, SYNTH_DIR, VIEW_LABELS,
                          WAFER_ANOMALIES, WORK_DIR, Shot4Config, decompose_shots, zernike_fit_matrix)
from s2_extract import LAYERS, SIGMAS_PX, VIEWS

sys.path.insert(0, str(SYNTH_DIR))
import step3_evaluate  # noqa: E402
from step3_evaluate import cluster, embed, log, score  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["font.family"] = ["Hiragino Sans", "Yu Gothic", "Meiryo", "Noto Sans CJK JP", "DejaVu Sans"]
step3_evaluate.CACHE_DIR = WORK_DIR / "embeddings"

SEED = 0
PCA_DIMS = 50                 # 距離を測る前に主成分分析で縮める次元
K_NEIGHBORS = 10
N_GROUPS = 8
FALSE_ALARM_RATE = 0.01
LOGISTIC_C = 0.1
UMAP_PARAMS = {"n_neighbors": 30, "min_dist": 0.0, "n_components": 10, "metric": "euclidean", "pre_pca": True}
HDBSCAN_GRID = [{"min_cluster_size": m, "min_samples": s, "cluster_selection_method": c}
                for m in (50, 100, 200, 400) for s in (5, 10) for c in ("eom", "leaf")]
STRENGTH_BINS = [0, 0.15, 0.3, 0.5, 0.8, np.inf]   # 異常の RMS ÷ Wafer成分の RMS
HANDMADE_LABELS = {"H_all": "数値: Zernike 全点まとめて", "H_mark": "数値: Zernike マークごと",
                   "H_shot": "数値: Shot分解（Shot中心のZernike＋Shot内の項）"}
TOKEN_LABELS = {"cls": "CLS", "patch": "パッチ平均"}


# ---------------------------------------------------------------------------
# 特徴量の組
# ---------------------------------------------------------------------------
def handmade_features(config: Shot4Config) -> dict[str, np.ndarray]:
    data = np.load(WORK_DIR / "shot4.npz")
    layout = pd.read_csv(RESULT_DIR / "layout.csv")
    shots = pd.read_csv(RESULT_DIR / "shots.csv")
    radius = config.base.wafer_radius_mm
    x, y = data["meas_x"].astype(np.float64), data["meas_y"].astype(np.float64)
    points = layout[["Mark_PosX", "Mark_PosY"]].to_numpy()
    _, pinv = zernike_fit_matrix(points, config.fit_terms, radius)
    features = {"H_all": np.hstack([x @ pinv.T, y @ pinv.T])}
    per_mark = []
    for mark in range(1, 5):
        rows = np.flatnonzero(layout["MarkNo"].to_numpy() == mark)
        _, pinv_m = zernike_fit_matrix(points[rows], config.fit_terms, radius)
        per_mark += [x[:, rows] @ pinv_m.T, y[:, rows] @ pinv_m.T]
    features["H_mark"] = np.hstack(per_mark)
    parts = decompose_shots(x, y, layout, len(shots), data["shot_index"])
    keep = parts["valid"]
    centers = shots[["Field_PosX", "Field_PosY"]].to_numpy()[keep]
    _, pinv_s = zernike_fit_matrix(centers, config.fit_terms, radius)
    _, pinv_i = zernike_fit_matrix(centers, config.intrafield_fit_terms, radius)
    blocks = [parts["Tx"][:, keep] @ pinv_s.T, parts["Ty"][:, keep] @ pinv_s.T]
    blocks += [parts[k][:, keep] @ pinv_i.T for k in ("magnification", "rotation", "ortho_a", "ortho_b")]
    features["H_shot"] = np.hstack(blocks)
    return features


def dinov2_feature_sets() -> list[dict]:
    """(画像化, 平滑化, 層, トークン, まとめ方) ごとの特徴量。B はつなげる・平均の2通り。"""
    sets = []
    for sigma in SIGMAS_PX:
        for view in VIEWS:
            stored = np.load(WORK_DIR / f"features_{view}_s{sigma}.npz")
            for layer in LAYERS:
                for token in ("cls", "patch"):
                    array = stored[f"{token}_L{layer + 1}"]          # (n, n_images, 384)
                    combos = [("concat", array.reshape(len(array), -1))]
                    if view == "B":
                        combos.append(("mean", array.mean(axis=1)))
                    for how, values in combos:
                        key = view if how == "concat" else "B_mean"
                        sets.append({"name": f"{key}_s{sigma}_L{layer + 1}_{token}", "view": key, "sigma": sigma,
                                     "layer": layer + 1, "token": token, "features": values})
    return sets


def reduce(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """基準の Wafer で標準化と主成分分析を決め、ほかにも同じ変換をかける。"""
    model = make_pipeline(StandardScaler(), PCA(n_components=min(PCA_DIMS, train.shape[1]), random_state=SEED))
    out = [model.fit_transform(train)]
    out += [model.transform(o) for o in others]
    return out


# ---------------------------------------------------------------------------
# 1. グループ分け
# ---------------------------------------------------------------------------
def grouping_metrics(features: np.ndarray, normal: pd.DataFrame) -> dict:
    (reduced,) = reduce(features)
    _, neighbors = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1).fit(reduced).kneighbors(reduced)
    neighbors = neighbors[:, 1:]
    out = {}
    for column, label in (("group", "knn_group"), ("wafer_kind", "knn_wafer_kind"), ("shot_kind", "knn_shot_kind")):
        truth = normal[column].to_numpy()
        out[label] = float((truth[neighbors] == truth[:, None]).mean())
    truth = normal["group"].to_numpy()
    out["kmeans_ari"] = float(adjusted_rand_score(truth, KMeans(N_GROUPS, n_init=10, random_state=SEED)
                                                  .fit_predict(reduced)))
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    predicted = cross_val_predict(LogisticRegression(C=LOGISTIC_C, max_iter=2000), reduced, truth, cv=folds)
    out["supervised_group_acc"] = float((predicted == truth).mean())
    return out


def hdbscan_best(name: str, features: np.ndarray, truth: np.ndarray) -> dict:
    embedding = embed(f"shot4|{name}", features, UMAP_PARAMS)
    rows = []
    for params in HDBSCAN_GRID:
        labels = cluster(embedding, params)
        rows.append({**params, **score(labels, truth)})
    best = max(rows, key=lambda r: r["ARI"])
    return {f"hdbscan_{k}": v for k, v in best.items()}


# ---------------------------------------------------------------------------
# 2. 異常検知
# ---------------------------------------------------------------------------
def detection_scores(features: np.ndarray, answer: pd.DataFrame) -> pd.DataFrame:
    """正常の半分を基準に、残りの正常と全異常を採点する。半分を入れ替えて2回。"""
    normal_index = answer.index[answer["anomaly_type"] == "none"].to_numpy()
    anomaly_index = answer.index[answer["anomaly_type"] != "none"].to_numpy()
    rng = np.random.default_rng(SEED)
    halves = np.zeros(len(normal_index), dtype=int)
    for g in range(N_GROUPS):  # グループごとに半分ずつ
        members = np.flatnonzero(answer.loc[normal_index, "group"].to_numpy() == g)
        halves[rng.permutation(members)[: len(members) // 2]] = 1
    rows = []
    for fold in (0, 1):
        reference = normal_index[halves != fold]
        test = np.concatenate([normal_index[halves == fold], anomaly_index])
        ref_reduced, test_reduced = reduce(features[reference], features[test])
        distance, _ = NearestNeighbors(n_neighbors=K_NEIGHBORS).fit(ref_reduced).kneighbors(test_reduced)
        rows.append(pd.DataFrame({"index": test, "fold": fold, "score": distance.mean(axis=1)}))
    return pd.concat(rows, ignore_index=True)


def detection_metrics(scores: pd.DataFrame, answer: pd.DataFrame) -> dict:
    out = {}
    per_fold = []
    for fold, part in scores.groupby("fold"):
        kinds = answer.loc[part["index"], "anomaly_type"].to_numpy()
        values = part["score"].to_numpy()
        threshold = np.quantile(values[kinds == "none"], 1 - FALSE_ALARM_RATE)
        row = {}
        for kind in ANOMALY_TYPES[1:]:
            mask = (kinds == "none") | (kinds == kind)
            row[f"auc_{kind}"] = roc_auc_score(kinds[mask] == kind, values[mask])
            row[f"det_{kind}"] = float((values[kinds == kind] > threshold).mean())
        row["auc_all"] = roc_auc_score(kinds != "none", values)
        row["det_all"] = float((values[kinds != "none"] > threshold).mean())
        per_fold.append(row)
    for key in per_fold[0]:
        out[key] = float(np.mean([r[key] for r in per_fold]))
    out["auc_wafer_mean"] = float(np.mean([out[f"auc_{k}"] for k in WAFER_ANOMALIES]))
    out["auc_shot_mean"] = float(np.mean([out[f"auc_{k}"] for k in SHOT_ANOMALIES]))
    out["auc_type_mean"] = float(np.mean([out[f"auc_{k}"] for k in ANOMALY_TYPES[1:]]))
    return out


def detection_by_strength(scores: pd.DataFrame, answer: pd.DataFrame, name: str) -> pd.DataFrame:
    rows = []
    for fold, part in scores.groupby("fold"):
        info = answer.loc[part["index"]].assign(score=part["score"].to_numpy())
        threshold = np.quantile(info.loc[info["anomaly_type"] == "none", "score"], 1 - FALSE_ALARM_RATE)
        anomalies = info[info["anomaly_type"] != "none"].copy()
        anomalies["ratio"] = anomalies["anomaly_rms_nm"] / anomalies["wafer_rms_nm"]
        anomalies["bin"] = pd.cut(anomalies["ratio"], STRENGTH_BINS)
        anomalies["detected"] = anomalies["score"] > threshold
        anomalies["scope"] = np.where(anomalies["anomaly_type"].isin(SHOT_ANOMALIES), "Shot内の異常", "Wafer面の異常")
        grouped = anomalies.groupby(["scope", "bin"], observed=True)["detected"].agg(["mean", "size"]).reset_index()
        rows.append(grouped.assign(fold=fold))
    out = pd.concat(rows).groupby(["scope", "bin"], observed=True).agg(rate=("mean", "mean"), n=("size", "mean"))
    return out.reset_index().assign(features=name)


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def display_name(row: pd.Series) -> str:
    if row["view"] in HANDMADE_LABELS:
        return HANDMADE_LABELS[row["view"]]
    view = {"A": "A まとめる", "B": "B マークごと（つなげる）", "B_mean": "B マークごと（平均）",
            "C": "C Shot成分に分解"}[row["view"]]
    return f"{view}  σ{int(row['sigma'])}・第{int(row['layer'])}層・{TOKEN_LABELS[row['token']]}"


def plot_grouping(best: pd.DataFrame) -> None:
    metrics = {"knn_group": "近傍の一致率（8グループ）", "knn_wafer_kind": "近傍の一致率（Wafer成分の形）",
               "knn_shot_kind": "近傍の一致率（Shot成分の形）", "kmeans_ari": "k-means の ARI",
               "hdbscan_ARI": "UMAP＋HDBSCAN の ARI", "supervised_group_acc": "参考: 教師ありの正解率"}
    long = best.melt(id_vars="label", value_vars=list(metrics), var_name="metric", value_name="value")
    long["metric"] = long["metric"].map(metrics)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    sns.barplot(data=long, x="metric", y="value", hue="label", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_xlabel("")
    ax.set_ylabel("値（1に近いほど良い）")
    ax.axhline(1 / N_GROUPS, color="gray", ls=":", lw=1)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title("グループ分け: 画像化ごとの最良の組（点線＝8グループを偶然に当てる 0.125）")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    save(fig, "02_grouping")


def plot_layer_heatmaps(table: pd.DataFrame) -> None:
    dinov2 = table[~table["view"].isin(HANDMADE_LABELS)].copy()
    dinov2["layer"] = dinov2["layer"].astype(int)
    dinov2["sigma"] = dinov2["sigma"].astype(int)
    dinov2["row"] = dinov2["view"].map({"A": "A", "B": "B つなげる", "B_mean": "B 平均", "C": "C"}) \
        + " σ" + dinov2["sigma"].astype(str)
    dinov2["col"] = "第" + dinov2["layer"].astype(str) + "層 " + dinov2["token"].map(TOKEN_LABELS)
    fig, axes = plt.subplots(1, 3, figsize=(23, 5.5), gridspec_kw={"wspace": 0.45})
    for ax, metric, title in zip(axes, ["knn_group", "knn_shot_kind", "auc_type_mean"],
                                 ["グループ分け: 近傍の一致率（8グループ）", "Shot成分の形の近傍の一致率",
                                  "異常検知: 種類ごとの AUC の平均"]):
        pivot = dinov2.pivot(index="row", columns="col", values=metric)
        pivot = pivot[sorted(pivot.columns, key=lambda c: (int(c[1:c.index("層")]), c))]
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis", ax=ax, cbar=False)
        ax.set_title(title)
        ax.set_xlabel(""), ax.set_ylabel("")
    save(fig, "03_layer_heatmaps")


def plot_detection(best: pd.DataFrame) -> None:
    columns = [f"auc_{k}" for k in ANOMALY_TYPES[1:]]
    matrix = best.set_index("label")[columns]
    matrix.columns = [ANOMALY_LABELS[k] for k in ANOMALY_TYPES[1:]]
    fig, ax = plt.subplots(figsize=(14, 0.55 * len(matrix) + 2))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0.5, vmax=1.0, ax=ax)
    ax.set_title("異常検知の AUC（正解を使わない。0.5＝見分けられない、1＝完全）。右の3列が Shot内（マーク間）の異常")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save(fig, "04_detection_auc")


def plot_strength(strength: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, scope in zip(axes, ["Wafer面の異常", "Shot内の異常"]):
        part = strength[strength["scope"] == scope].copy()
        part["bin"] = part["bin"].astype(str)
        sns.lineplot(data=part, x="bin", y="rate", hue="features", marker="o", ax=ax)
        ax.set_title(f"{scope}: 誤報1%での検出率")
        ax.set_xlabel("異常の大きさ ÷ Wafer成分の大きさ（RMS）")
        ax.set_ylabel("検出率")
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7)
    save(fig, "05_detection_by_strength")


def plot_umap(chosen: list[tuple[str, str, np.ndarray]], normal: pd.DataFrame) -> None:
    params = {**UMAP_PARAMS, "n_components": 2}
    fig, axes = plt.subplots(1, len(chosen), figsize=(5.2 * len(chosen), 5))
    palette = sns.color_palette("tab10", N_GROUPS)
    for ax, (name, label, features) in zip(axes, chosen):
        embedding = embed(f"shot4|{name}", features, params)
        for g in range(N_GROUPS):
            mask = normal["group"].to_numpy() == g
            ax.scatter(*embedding[mask].T, s=2, color=palette[g], label=f"グループ{g}")
        ax.set_title(label, fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    axes[-1].legend(markerscale=5, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.suptitle("正常な Wafer の UMAP（2次元）。色＝正解のグループ（0と1、2と3、4と5、6と7は Shot成分の形だけが違う）")
    save(fig, "06_umap_groups")


# ---------------------------------------------------------------------------
def main() -> int:
    config = Shot4Config()
    step3_evaluate.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    answer = pd.read_csv(RESULT_DIR / "answer_key.csv")
    normal_mask = (answer["anomaly_type"] == "none").to_numpy()
    normal = answer[normal_mask].reset_index(drop=True)

    sets = dinov2_feature_sets()
    for key, values in handmade_features(config).items():
        sets.append({"name": key, "view": key, "sigma": np.nan, "layer": np.nan, "token": "", "features": values})
    rows, all_scores = [], {}
    for item in sets:
        features = item["features"].astype(np.float64)
        row = {k: item[k] for k in ("name", "view", "sigma", "layer", "token")}
        row["dims"] = features.shape[1]
        row.update(grouping_metrics(features[normal_mask], normal))
        scores = detection_scores(features, answer)
        all_scores[item["name"]] = scores
        row.update(detection_metrics(scores, answer))
        rows.append(row)
        log(f"{item['name']}: 近傍 {row['knn_group']:.3f} k-means {row['kmeans_ari']:.3f} "
            f"AUC平均 {row['auc_type_mean']:.3f}")
    table = pd.DataFrame(rows)
    table.to_csv(RESULT_DIR / "all_feature_sets.csv", index=False)

    # 画像化ごとに、グループ分け・異常検知それぞれで最良の組を選ぶ（同じデータで選ぶので少し甘めの値）
    lookup = {item["name"]: item for item in sets}
    views = ["A", "B", "B_mean", "C", "H_all", "H_mark", "H_shot"]
    best_group = table.loc[[table[table["view"] == v]["knn_group"].idxmax() for v in views]].copy()
    best_detect = table.loc[[table[table["view"] == v]["auc_type_mean"].idxmax() for v in views]].copy()
    for frame in (best_group, best_detect):
        frame["label"] = frame.apply(display_name, axis=1)
    hdb = []
    for _, row in best_group.iterrows():
        hdb.append(hdbscan_best(row["name"], lookup[row["name"]]["features"][normal_mask].astype(np.float64),
                                normal["group"].to_numpy()))
        log(f"HDBSCAN {row['name']}: ARI {hdb[-1]['hdbscan_ARI']:.3f}")
    best_group = pd.concat([best_group.reset_index(drop=True), pd.DataFrame(hdb)], axis=1)
    best_group.to_csv(RESULT_DIR / "best_grouping.csv", index=False)
    best_detect.to_csv(RESULT_DIR / "best_detection.csv", index=False)

    strength = pd.concat([detection_by_strength(all_scores[n], answer, lbl)
                          for n, lbl in zip(best_detect["name"], best_detect["label"])])
    strength.to_csv(RESULT_DIR / "detection_by_strength.csv", index=False)

    plot_grouping(best_group)
    plot_layer_heatmaps(table)
    plot_detection(best_detect)
    plot_strength(strength[strength["features"].isin(best_detect["label"].iloc[[0, 1, 3, 4]])])
    chosen = [(r["name"], r["label"], lookup[r["name"]]["features"][normal_mask].astype(np.float64))
              for _, r in best_group[best_group["view"].isin(["A", "B", "C", "H_shot"])].iterrows()]
    plot_umap(chosen, normal)

    summary = {
        "grouping": best_group[["name", "label", "knn_group", "knn_wafer_kind", "knn_shot_kind", "kmeans_ari",
                                "hdbscan_ARI", "supervised_group_acc"]].round(3).to_dict(orient="records"),
        "detection": best_detect[["name", "label", "auc_all", "det_all", "auc_wafer_mean", "auc_shot_mean",
                                  "auc_type_mean"] + [f"auc_{k}" for k in ANOMALY_TYPES[1:]]]
        .round(3).to_dict(orient="records"),
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("完了")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
