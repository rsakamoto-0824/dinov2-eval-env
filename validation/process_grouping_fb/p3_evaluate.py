"""手順3: 学習期間の計測からプロセス（成膜×熱処理）のグループ分けを自動で決め、量産期間で FB を回して OVL を比べる。

グループ分けの決め方（どれも学習期間の計測だけを使う。露光機ごとの平均は先に引く）
  none        : プロセスでは分けない（露光機だけで分ける。今の運用に当たる）
  all         : 成膜×熱処理の 12 通りをすべて分ける
  true        : 正解の 6 グループ（模擬の中でだけ分かる参考値）
  num_ward    : 組み合わせごとの「FB で補正できる係数」の平均を、階層クラスタリング（Ward 法）で G 個にまとめる
  dino_<A/B/C>_ward : 組み合わせごとの DINOv2 特徴量の平均を、Ward 法で G 個にまとめる
  num_hdbscan / dino_C_hdbscan : Wafer ごとに UMAP＋HDBSCAN でまとまりを作り、組み合わせを多数決で割り当てる（G は自動）

FB の模擬（量産期間 720 Lot）
  露光機×グループごとに補正値を持つ。Lot を流すときはその補正値で補正し、Lot のうち 2 枚を計測して、
  補正できる項（Z1～Z16＋Shot 内 1次）の係数を指数加重移動平均（重み 0.4）で更新する。
  学習期間の Lot も同じ規則で流して、量産期間の初めの補正値にする。
  OVL は Wafer ごとの |平均|＋3σ（X・Y の大きい方）を、量産期間の全 Wafer（18,000枚）で平均した値。

使い方: python p3_evaluate.py
出力  : results/*.csv, results/summary.json, results/figures/02_*.png ～ 05_*.png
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
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from pg_common import (COMBO_NAMES, COMBOS, EXPOSURE_TOOLS, FIGURE_DIR, RESULT_DIR, SHOT4_DIR, WORK_DIR, Geometry,
                       ProcessConfig, ovl_m3s, true_group)

sys.path.insert(0, str(SHOT4_DIR))
from shot4_common import SYNTH_DIR  # noqa: E402

sys.path.insert(0, str(SYNTH_DIR))
import step3_evaluate  # noqa: E402
from step3_evaluate import cluster, embed, log  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["font.family"] = ["Hiragino Sans", "Yu Gothic", "Meiryo", "Noto Sans CJK JP", "DejaVu Sans"]
step3_evaluate.CACHE_DIR = WORK_DIR / "embeddings"

N_COMBOS = len(COMBOS)
DINO_FEATURES = {"A": "patch_L6", "B": "cls_L6", "C": "patch_L3"}   # 検証 shot4_channels で良かった層・トークン
UMAP_PARAMS = {"n_neighbors": 30, "min_dist": 0.0, "n_components": 10, "metric": "euclidean", "pre_pca": True}
HDBSCAN_PARAMS = {"min_cluster_size": 100, "min_samples": 10, "cluster_selection_method": "eom"}
SUBSAMPLE_SIZES = [2, 4, 8, 16, 32, 240]   # 組み合わせ 1 通りあたりの学習用の計測枚数（240 は全部）
SUBSAMPLE_REPEATS = 20
SUBSAMPLE_SEED = 7
SATURATION_SHARE = 0.9          # 「改善量の 9 割に届く最小のグループ数」を目安として示す
METHOD_LABELS = {
    "num_ward": "数値（FB係数）＋Ward法",
    "dino_A_ward": "DINOv2 A まとめる＋Ward法",
    "dino_B_ward": "DINOv2 B マークごと＋Ward法",
    "dino_C_ward": "DINOv2 C Shot成分に分解＋Ward法",
    "num_hdbscan": "数値（FB係数）＋UMAP・HDBSCAN",
    "dino_C_hdbscan": "DINOv2 C＋UMAP・HDBSCAN",
    "none": "分けない（露光機のみ）",
    "all": "12通りすべて分ける",
    "true": "正解の6グループ（参考）",
}


# ---------------------------------------------------------------------------
# データ
# ---------------------------------------------------------------------------
def load() -> dict:
    data = dict(np.load(WORK_DIR / "process.npz"))
    data["lots"] = pd.read_csv(RESULT_DIR / "lots.csv")
    data["info"] = pd.read_csv(WORK_DIR / "learning_info.csv")
    learning = np.load(WORK_DIR / "learning_values.npz")
    data["values_x"], data["values_y"] = learning["values_x"], learning["values_y"]
    return data


def coef_weights(geo: Geometry) -> np.ndarray:
    """係数 1 あたりの OVL への効き（基底の RMS）。係数を nm の大きさにそろえて比べるために使う。"""
    weight = np.sqrt(np.mean(geo.fb_basis ** 2, axis=0))
    return np.tile(weight, 2)


# ---------------------------------------------------------------------------
# グループ分け（組み合わせ 12 通り → グループ番号）
# ---------------------------------------------------------------------------
def ward_mappings(combo_vectors: np.ndarray) -> dict[int, np.ndarray]:
    tree = linkage(combo_vectors, method="ward")
    return {g: fcluster(tree, g, criterion="maxclust") - 1 for g in range(1, N_COMBOS + 1)}


def combo_means(features: np.ndarray, combo_id: np.ndarray) -> np.ndarray:
    return np.stack([features[combo_id == c].mean(axis=0) for c in range(N_COMBOS)])


def hdbscan_mapping(name: str, features: np.ndarray, combo_id: np.ndarray) -> tuple[np.ndarray, dict]:
    """Wafer ごとのクラスタを作り、組み合わせごとに一番多いクラスタへ割り当てる。"""
    embedding = embed(f"process|{name}", features, UMAP_PARAMS)
    labels = cluster(embedding, HDBSCAN_PARAMS)
    mapping = np.zeros(N_COMBOS, dtype=int)
    for c in range(N_COMBOS):
        own = labels[(combo_id == c) & (labels >= 0)]
        mapping[c] = np.bincount(own).argmax() if len(own) else labels.max() + 1 + c  # 割り当てなしは単独
    _, mapping = np.unique(mapping, return_inverse=True)
    return mapping, {"n_clusters": int(labels.max() + 1), "noise_fraction": float((labels < 0).mean())}


# ---------------------------------------------------------------------------
# FB の模擬
# ---------------------------------------------------------------------------
class FeedbackSimulator:
    def __init__(self, data: dict, geo: Geometry, config: ProcessConfig):
        self.geo, self.config = geo, config
        self.lots = data["lots"]
        lot_rows = pd.Series(np.arange(len(data["wafer_lot"]))).groupby(data["wafer_lot"]).apply(np.array)
        self.lot_rows = lot_rows.to_dict()
        self.true_x, self.true_y = data["true_x"], data["true_y"]
        measured = data["wafer_measured"]
        coef = np.zeros((len(measured), 2 * geo.n_fb))
        coef[measured] = geo.to_coef(data["meas_x"][measured].astype(np.float64),
                                     data["meas_y"][measured].astype(np.float64))
        self.measured, self.coef = measured, coef
        self.exposure = self.lots["exposure"].map(EXPOSURE_TOOLS.index).to_numpy()
        self.combo = self.lots["combo_id"].to_numpy()
        self.production = (self.lots["phase"] == "production").to_numpy()

    def run(self, mapping: np.ndarray) -> np.ndarray:
        """量産期間の Wafer ごとの OVL（|平均|＋3σ）を返す。"""
        lam = self.config.ewma_lambda
        state: dict[tuple[int, int], np.ndarray] = {}
        scores = []
        for lot in range(len(self.lots)):
            key = (int(self.exposure[lot]), int(mapping[self.combo[lot]]))
            rows = self.lot_rows[lot]
            if self.production[lot]:
                correction = state.get(key, np.zeros(2 * self.geo.n_fb))
                cx, cy = self.geo.from_coef(correction)
                scores.append(ovl_m3s(self.true_x[rows] - cx, self.true_y[rows] - cy))
            observed = self.coef[rows[self.measured[rows]]].mean(axis=0)
            state[key] = observed if key not in state else lam * observed + (1 - lam) * state[key]
        return np.concatenate(scores)

    def floor(self) -> np.ndarray:
        """Wafer ごとに自分自身の係数で補正した場合（どんな FB でも届かない下限）。"""
        rows = np.concatenate([self.lot_rows[lot] for lot in np.flatnonzero(self.production)])
        tx, ty = self.true_x[rows].astype(np.float64), self.true_y[rows].astype(np.float64)
        fx, fy = self.geo.from_coef(self.geo.to_coef(tx, ty))
        return ovl_m3s(tx - fx, ty - fy)


def explained_share(values: np.ndarray, combo_id: np.ndarray, mapping: np.ndarray) -> float:
    """学習期間だけで出せる目安: 組み合わせの違いのうち、グループ分けで説明できる割合。

    組み合わせごとの平均の散らばり（枚数で重み付け）のうち、グループ平均で表せる分。1 なら全部分けたのと同じ。
    """
    counts = np.bincount(combo_id, minlength=N_COMBOS).astype(float)
    means = combo_means(values, combo_id)
    overall = np.average(means, axis=0, weights=counts)
    total = np.sum(counts[:, None] * (means - overall) ** 2)
    grouped = np.zeros_like(means)
    for g in np.unique(mapping):
        members = mapping == g
        grouped[members] = np.average(means[members], axis=0, weights=counts[members])
    between = np.sum(counts[:, None] * (grouped - overall) ** 2)
    return float(between / total)


def subsample_study(features: dict, combo_id: np.ndarray, simulator, baseline: float) -> pd.DataFrame:
    """学習期間の計測枚数を減らしたとき、正解の 6 グループを見つけられるか（20回の平均）。"""
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    truth = [true_group(c) for c in COMBOS]
    rows = []
    for n in SUBSAMPLE_SIZES:
        for rep in range(SUBSAMPLE_REPEATS):
            picks = np.concatenate([rng.choice(np.flatnonzero(combo_id == c), n, replace=False)
                                    for c in range(N_COMBOS)])
            for name, values in features.items():
                means = combo_means(values[picks], combo_id[picks])
                mapping = ward_mappings(means)[6]
                score = float(simulator.run(mapping).mean())
                rows.append({"method": f"{name}_ward", "wafers_per_combo": n, "repeat": rep,
                             "ari_vs_true": adjusted_rand_score(truth, mapping), "improvement_nm": baseline - score})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
def save(fig, name: str) -> None:
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_curves(curves: pd.DataFrame, points: pd.DataFrame, baseline: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    styles = {"num_ward": ("tab:red", "o"), "dino_A_ward": ("tab:blue", "s"), "dino_B_ward": ("tab:orange", "^"),
              "dino_C_ward": ("tab:green", "D")}
    for method, part in curves.groupby("method", sort=False):
        color, marker = styles[method]
        axes[0].plot(part["n_groups"], part["improvement_nm"], marker=marker, color=color, label=METHOD_LABELS[method])
        axes[1].plot(part["n_groups"] * len(EXPOSURE_TOOLS), part["improvement_nm"], marker=marker, color=color,
                     label=METHOD_LABELS[method])
    star_colors = {"true": "black", "num_hdbscan": "tab:purple", "dino_C_hdbscan": "tab:olive"}
    for _, row in points[points["method"].isin(star_colors)].iterrows():
        for ax, x in zip(axes, [row["n_groups"], row["n_groups"] * len(EXPOSURE_TOOLS)]):
            ax.scatter(x, row["improvement_nm"], s=160, marker="*", zorder=5, color=star_colors[row["method"]],
                       label=f"★ {METHOD_LABELS[row['method']]}（{row['n_groups']}グループ）")
    axes[0].set_xlabel("プロセスのグループ数（露光機ごと）")
    axes[1].set_xlabel("FB で管理する補正値の数（露光機3台 × グループ数）")
    for ax in axes:
        ax.set_ylabel("OVL の改善量 [nm]（分けない場合との差）")
        ax.axhline(0, color="gray", lw=0.8)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].set_title("左端＝分けない（今の運用）、右端＝12通りすべて分ける", fontsize=9)
    fig.suptitle(f"グループ数と OVL の改善量（分けない場合の OVL = {baseline:.2f}nm、|平均|＋3σ の Wafer 平均）")
    save(fig, "02_improvement_curve")


def plot_mappings(mappings: dict[str, np.ndarray]) -> None:
    names = list(mappings)
    matrix = np.stack([mappings[n] for n in names])
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(names) + 1.5))
    ax.imshow(matrix, cmap="tab20", aspect="auto")
    for i in range(len(names)):
        for c in range(N_COMBOS):
            ax.text(c, i, str(matrix[i, c]), ha="center", va="center", fontsize=8)
    ax.set_xticks(range(N_COMBOS), COMBO_NAMES)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_title("成膜×熱処理 12 通りの割り当て（数字＝グループ番号、同じ色＝同じグループ）。グループ数 6 の場合")
    save(fig, "03_mappings")


def plot_tree(vectors: dict[str, np.ndarray]) -> None:
    from scipy.cluster.hierarchy import dendrogram
    fig, axes = plt.subplots(1, len(vectors), figsize=(5 * len(vectors), 4))
    for ax, (name, values) in zip(axes, vectors.items()):
        dendrogram(linkage(values, method="ward"), labels=COMBO_NAMES, ax=ax, color_threshold=0)
        ax.set_title(METHOD_LABELS[name], fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("組み合わせの近さ（樹形図）。下で早くつながるほど似ている")
    save(fig, "04_dendrograms")


def plot_subsample(study: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for method, part in study.groupby("method", sort=False):
        mean = part.groupby("wafers_per_combo")[["ari_vs_true", "improvement_nm"]].mean()
        for ax, column in zip(axes, ["ari_vs_true", "improvement_nm"]):
            ax.plot(mean.index, mean[column], marker="o", label=METHOD_LABELS[method])
    for ax, title in zip(axes, ["正解の6グループとの一致度（ARI）", "6グループで FB したときの OVL 改善量 [nm]"]):
        ax.set_xscale("log")
        ax.set_xticks(SUBSAMPLE_SIZES, [str(n) for n in SUBSAMPLE_SIZES])
        ax.set_xlabel("組み合わせ 1 通りあたりの学習用の計測枚数")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("学習用の計測が少ないときの安定性（グループ数 6、ランダムに選び直して 20 回の平均）")
    save(fig, "06_learning_size")


def plot_tradeoff(tradeoff: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    part = tradeoff[tradeoff["method"] == "num_ward"]
    ax.bar(part["n_groups"], part["gain_per_added_group_nm"], color="tab:red", alpha=0.7)
    ax.set_xlabel("プロセスのグループ数")
    ax.set_ylabel("グループを 1 つ増やしたときの改善量 [nm]")
    ax.set_title("数値（FB係数）＋Ward法: グループを1つ増やすごとの OVL 改善の増分")
    ax.axhline(0, color="gray", lw=0.8)
    save(fig, "05_marginal_gain")


# ---------------------------------------------------------------------------
def main() -> int:
    config = ProcessConfig()
    step3_evaluate.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    geo = Geometry(config)
    data = load()
    info = data["info"]
    combo_id = info["combo_id"].to_numpy()

    # 学習期間の Wafer ごとの特徴量（露光機ごとの平均は引いてある）
    weights = coef_weights(geo)
    num_features = geo.to_coef(data["values_x"], data["values_y"]) * weights    # 係数 × 基底の RMS ≒ nm
    features = {"num": num_features}
    for view, key in DINO_FEATURES.items():
        stored = np.load(WORK_DIR / f"features_{view}.npz")[key]
        features[f"dino_{view}"] = StandardScaler().fit_transform(stored.reshape(len(stored), -1))

    simulator = FeedbackSimulator(data, geo, config)
    baseline_scores = simulator.run(np.zeros(N_COMBOS, dtype=int))
    baseline = float(baseline_scores.mean())
    floor = float(simulator.floor().mean())
    log(f"分けない場合 {baseline:.3f}nm、下限 {floor:.3f}nm")

    rows, mappings_g6, tree_vectors = [], {}, {}
    for name, values in features.items():
        means = combo_means(values, combo_id)
        tree_vectors[f"{name}_ward"] = means
        for g, mapping in ward_mappings(means).items():
            score = float(simulator.run(mapping).mean())
            rows.append({"method": f"{name}_ward", "n_groups": g, "ovl_nm": score, "improvement_nm": baseline - score,
                         "learning_explained": explained_share(num_features, combo_id, mapping),
                         "ari_vs_true": adjusted_rand_score([true_group(c) for c in COMBOS], mapping),
                         "mapping": " ".join(map(str, mapping))})
            if g == 6:
                mappings_g6[METHOD_LABELS[f"{name}_ward"]] = mapping
        log(f"{name}_ward 完了")
    curves = pd.DataFrame(rows)

    point_rows = []
    references = {"none": np.zeros(N_COMBOS, dtype=int), "all": np.arange(N_COMBOS),
                  "true": np.array([true_group(c) for c in COMBOS])}
    extra = {}
    for name in ("num", "dino_C"):
        mapping, stats = hdbscan_mapping(name, features[name], combo_id)
        references[f"{name}_hdbscan"] = mapping
        extra[f"{name}_hdbscan"] = stats
    for name, mapping in references.items():
        score = float(simulator.run(mapping).mean())
        point_rows.append({"method": name, "n_groups": int(len(np.unique(mapping))), "ovl_nm": score,
                           "improvement_nm": baseline - score,
                           "ari_vs_true": adjusted_rand_score([true_group(c) for c in COMBOS], mapping),
                           "mapping": " ".join(map(str, mapping)), **extra.get(name, {})})
        mappings_g6.setdefault(METHOD_LABELS[name], mapping)
    points = pd.DataFrame(point_rows)

    # 改善量の 9 割に届く最小のグループ数と、1 グループ増やしたときの増分
    tradeoff = []
    for method, part in curves.groupby("method", sort=False):
        part = part.sort_values("n_groups")
        best = part["improvement_nm"].max()
        enough = part.loc[part["improvement_nm"] >= SATURATION_SHARE * best, "n_groups"].min()
        gains = part["improvement_nm"].diff().fillna(part["improvement_nm"])
        for (_, row), gain in zip(part.iterrows(), gains):
            tradeoff.append({"method": method, "n_groups": row["n_groups"], "improvement_nm": row["improvement_nm"],
                             "gain_per_added_group_nm": gain, "best_improvement_nm": best,
                             "groups_for_90pct": int(enough)})
    tradeoff = pd.DataFrame(tradeoff)

    study = subsample_study(features, combo_id, simulator, baseline)
    study.to_csv(RESULT_DIR / "learning_size_study.csv", index=False)
    plot_subsample(study)
    log("学習枚数の検討 完了")
    curves.to_csv(RESULT_DIR / "improvement_curves.csv", index=False)
    points.to_csv(RESULT_DIR / "reference_points.csv", index=False)
    tradeoff.to_csv(RESULT_DIR / "tradeoff.csv", index=False)
    plot_curves(curves, points, baseline)
    plot_mappings(mappings_g6)
    plot_tree({k: v for k, v in tree_vectors.items() if k in ("num_ward", "dino_A_ward", "dino_C_ward")})
    plot_tradeoff(tradeoff)

    summary = {"baseline_ovl_nm": round(baseline, 3), "floor_ovl_nm": round(floor, 3),
               "curves": curves.drop(columns="mapping").round(3).to_dict(orient="records"),
               "points": points.round(3).to_dict(orient="records"),
               "groups_for_90pct": tradeoff.groupby("method")["groups_for_90pct"].first().to_dict(),
               "learning_size": study.groupby(["method", "wafers_per_combo"])[["ari_vs_true", "improvement_nm"]]
               .mean().round(3).reset_index().to_dict(orient="records")}
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(curves.drop(columns="mapping").round(3).to_string(index=False))
    print(points.round(3).to_string(index=False))
    log("完了")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
