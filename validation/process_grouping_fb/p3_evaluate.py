"""手順3: 人が指定したグループ数 G ごとに、成膜×熱処理チャンバーの組み合わせ（20通り）のグループ分けを
いくつかの手法で決め、量産期間で FB を回して OVL を比べる。

グループ分けの手法（どれも学習期間の計測だけを使う。露光機ごとの平均は先に引く）
  特徴量は「FB で補正できる係数（基底の RMS をかけて nm にそろえたもの）」か「DINOv2 の特徴量」。
  組み合わせごとに平均した 20 個のベクトルを、次の手法で G 個にまとめる。
    ward / average / complete : 階層クラスタリング（つなぎ方の違い）
    kmeans                    : k-means（組み合わせの Lot 数で重み付け）
    spectral                  : スペクトラルクラスタリング（近さのつながりで分ける）
    local                     : ward と kmeans の良い方から、組み合わせを1つずつ別グループへ動かして
                                「グループ内の散らばり」を最小にする（FB 後の残りを直接小さくする）
    tree                      : 決定木。「どのチャンバーを通ったか」で Wafer の係数を説明し、葉をグループにする
    factor                    : 成膜チャンバーと熱処理チャンバーを工程ごとにまとめ、その掛け合わせをグループにする
  参考: 分けない（G=1）、全部分ける（G=20）、正解の 12 グループ、装置だけで分けた 4 グループ（チャンバーを区別しない）

FB の模擬（量産期間 1,200 Lot）
  露光機×グループごとに補正値を持つ。Lot を流すときはその補正値で補正し、Lot のうち 2 枚を計測して、
  補正できる項（Z1～Z16＋Shot 内 1次）の係数を指数加重移動平均（重み 0.4）で更新する。
  OVL は Wafer ごとの |平均|＋3σ（X・Y の大きい方）を、量産期間の全 Wafer（30,000枚）で平均した値。

使い方: python p3_evaluate.py
出力  : results/*.csv, results/summary.json, results/figures/02_*.png ～ 06_*.png
"""
from __future__ import annotations

import json
import logging
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from pg_common import (ANNEAL_CHAMBERS, ANNEAL_NAMES, COMBO_NAMES, COMBOS, DEPOSITION_CHAMBERS, DEPOSITION_NAMES,
                       EXPOSURE_TOOLS, FIGURE_DIR, N_TRUE_GROUPS, RESULT_DIR, TRANSFORM_LABELS, WORK_DIR, Geometry,
                       ProcessConfig, ovl_m3s, true_group)

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning)
plt.rcParams["font.family"] = ["Hiragino Sans", "Yu Gothic", "Meiryo", "Noto Sans CJK JP", "DejaVu Sans"]

N_COMBOS = len(COMBOS)
SEED = 0
GROUP_COUNTS = list(range(1, N_COMBOS + 1))
TABLE_GROUP_COUNTS = [2, 3, 4, 6, 8, 12, 16]
DINO_FEATURES = {"A": "patch_L6", "B": "cls_L6", "C": "patch_L3"}   # 検証 shot4_channels で良かった層・トークン
KMEANS_INITS = 100
LOCAL_MAX_ROUNDS = 50
TREE_MIN_SAMPLES_LEAF = 8
SUBSAMPLE_SIZES = [4, 8, 16, 32, 144]   # 組み合わせ 1 通りあたりの学習用の計測枚数（144 は全部）
SUBSAMPLE_REPEATS = 10
SUBSAMPLE_GROUPS = [6, 12]
SUBSAMPLE_SEED = 7
METHOD_LABELS = {
    "num_ward": "FB係数＋階層（Ward）",
    "num_average": "FB係数＋階層（平均）",
    "num_complete": "FB係数＋階層（最遠）",
    "num_kmeans": "FB係数＋k-means",
    "num_spectral": "FB係数＋スペクトラル",
    "num_local": "FB係数＋入れ替えで最適化",
    "num_tree": "FB係数＋決定木（通過チャンバー）",
    "num_factor": "FB係数＋工程ごとにまとめて掛け合わせ",
    "dino_A_ward": "DINOv2 A まとめる＋階層（Ward）",
    "dino_B_ward": "DINOv2 B マークごと＋階層（Ward）",
    "dino_C_ward": "DINOv2 C Shot成分に分解＋階層（Ward）",
}
NUMERIC_METHODS = ["num_ward", "num_average", "num_complete", "num_kmeans", "num_spectral", "num_local", "num_tree",
                   "num_factor"]
DINO_METHODS = ["dino_A_ward", "dino_B_ward", "dino_C_ward"]


def log(message: str) -> None:
    import time
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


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
    return np.tile(np.sqrt(np.mean(geo.fb_basis ** 2, axis=0)), 2)


def combo_means(features: np.ndarray, combo_id: np.ndarray) -> np.ndarray:
    return np.stack([features[combo_id == c].mean(axis=0) for c in range(N_COMBOS)])


def relabel(mapping: np.ndarray) -> np.ndarray:
    return np.unique(mapping, return_inverse=True)[1]


def within_sse(means: np.ndarray, counts: np.ndarray, mapping: np.ndarray) -> float:
    total = 0.0
    for g in np.unique(mapping):
        members = mapping == g
        center = np.average(means[members], axis=0, weights=counts[members])
        total += float(np.sum(counts[members, None] * (means[members] - center) ** 2))
    return total


def explained_share(means: np.ndarray, counts: np.ndarray, mapping: np.ndarray) -> float:
    """学習期間だけで出せる目安: 組み合わせの違いのうち、グループ分けで説明できる割合。"""
    total = within_sse(means, counts, np.zeros(len(means), dtype=int))
    return float(1 - within_sse(means, counts, mapping) / total)


# ---------------------------------------------------------------------------
# グループ分けの手法（組み合わせ 20 通り → グループ番号）
# ---------------------------------------------------------------------------
def hierarchical(means: np.ndarray, g: int, method: str) -> np.ndarray:
    return relabel(fcluster(linkage(means, method=method), g, criterion="maxclust"))


def kmeans(means: np.ndarray, counts: np.ndarray, g: int) -> np.ndarray:
    model = KMeans(g, n_init=KMEANS_INITS, random_state=SEED)
    return relabel(model.fit_predict(means, sample_weight=counts))


def spectral(means: np.ndarray, g: int) -> np.ndarray:
    if g in (1, len(means)):
        return np.arange(len(means)) if g == len(means) else np.zeros(len(means), dtype=int)
    distances = np.linalg.norm(means[:, None] - means[None], axis=-1)
    gamma = 1 / np.median(distances[distances > 0]) ** 2
    model = SpectralClustering(g, affinity="rbf", gamma=gamma, assign_labels="discretize", random_state=SEED)
    return relabel(model.fit_predict(means))


def local_search(means: np.ndarray, counts: np.ndarray, start: np.ndarray, g: int) -> np.ndarray:
    """組み合わせを1つずつ別のグループへ動かし、グループ内の散らばりが減る限り続ける。"""
    mapping = start.copy()
    best = within_sse(means, counts, mapping)
    for _ in range(LOCAL_MAX_ROUNDS):
        improved = False
        for c in range(len(means)):
            if np.sum(mapping == mapping[c]) == 1:
                continue  # グループを空にしない
            for target in range(g):
                if target == mapping[c]:
                    continue
                trial = mapping.copy()
                trial[c] = target
                score = within_sse(means, counts, trial)
                if score < best - 1e-9:
                    mapping, best, improved = trial, score, True
        if not improved:
            break
    return relabel(mapping)


def route_onehot(combo_id: np.ndarray) -> np.ndarray:
    columns = []
    for c in combo_id:
        d, h = COMBOS[c]
        columns.append([float(d == name) for name in DEPOSITION_NAMES] + [float(h == name) for name in ANNEAL_NAMES])
    return np.array(columns)


def tree(features: np.ndarray, combo_id: np.ndarray, g: int) -> np.ndarray:
    """通過したチャンバー（0/1）から Wafer の係数を説明する決定木。葉の数を G に制限する。"""
    if g == 1:
        return np.zeros(N_COMBOS, dtype=int)
    model = DecisionTreeRegressor(max_leaf_nodes=g, min_samples_leaf=TREE_MIN_SAMPLES_LEAF, random_state=SEED)
    model.fit(route_onehot(combo_id), features)
    return relabel(model.apply(route_onehot(np.arange(N_COMBOS))))


def factor(means: np.ndarray, counts: np.ndarray, g: int) -> np.ndarray:
    """成膜チャンバーを a 個、熱処理チャンバーを b 個にまとめ、a×b ≦ G のうち説明割合が最大のものを選ぶ。"""
    grid = means.reshape(len(DEPOSITION_NAMES), len(ANNEAL_NAMES), -1)
    dep_effect, ann_effect = grid.mean(axis=1), grid.mean(axis=0)
    best, best_share = np.zeros(N_COMBOS, dtype=int), -np.inf
    for a in range(1, len(DEPOSITION_NAMES) + 1):
        for b in range(1, len(ANNEAL_NAMES) + 1):
            if a * b > g:
                continue
            dep = hierarchical(dep_effect, a, "ward") if a > 1 else np.zeros(len(DEPOSITION_NAMES), dtype=int)
            ann = hierarchical(ann_effect, b, "ward") if b > 1 else np.zeros(len(ANNEAL_NAMES), dtype=int)
            mapping = np.array([dep[DEPOSITION_NAMES.index(d)] * b + ann[ANNEAL_NAMES.index(h)] for d, h in COMBOS])
            share = explained_share(means, counts, mapping)
            if share > best_share + 1e-12:
                best, best_share = relabel(mapping), share
    return best


def all_mappings(features: dict, combo_id: np.ndarray, groups: list[int]) -> dict[tuple[str, int], np.ndarray]:
    counts = np.bincount(combo_id, minlength=N_COMBOS).astype(float)
    num = features["num"]
    means = combo_means(num, combo_id)
    out = {}
    for g in groups:
        out[("num_ward", g)] = hierarchical(means, g, "ward")
        out[("num_average", g)] = hierarchical(means, g, "average")
        out[("num_complete", g)] = hierarchical(means, g, "complete")
        out[("num_kmeans", g)] = kmeans(means, counts, g)
        out[("num_spectral", g)] = spectral(means, g)
        start = min((out[("num_ward", g)], out[("num_kmeans", g)]), key=lambda m: within_sse(means, counts, m))
        out[("num_local", g)] = local_search(means, counts, start, g)
        out[("num_tree", g)] = tree(num, combo_id, g)
        out[("num_factor", g)] = factor(means, counts, g)
        for view in "ABC":
            key = f"dino_{view}"
            if key in features:
                out[(f"{key}_ward", g)] = hierarchical(combo_means(features[key], combo_id), g, "ward")
    return out


# ---------------------------------------------------------------------------
# FB の模擬
# ---------------------------------------------------------------------------
class FeedbackSimulator:
    def __init__(self, data: dict, geo: Geometry, config: ProcessConfig):
        self.geo, self.config = geo, config
        self.lots = data["lots"]
        order = np.argsort(data["wafer_lot"], kind="stable")
        bounds = np.searchsorted(data["wafer_lot"][order], np.arange(len(self.lots) + 1))
        self.lot_rows = [order[bounds[i]:bounds[i + 1]] for i in range(len(self.lots))]
        self.true_x, self.true_y = data["true_x"], data["true_y"]
        measured = data["wafer_measured"]
        coef = np.zeros((len(measured), 2 * geo.n_fb))
        coef[measured] = geo.to_coef(data["meas_x"][measured].astype(np.float64),
                                     data["meas_y"][measured].astype(np.float64))
        self.observed = np.stack([coef[rows[measured[rows]]].mean(axis=0) for rows in self.lot_rows])
        self.exposure = self.lots["exposure"].map(EXPOSURE_TOOLS.index).to_numpy()
        self.combo = self.lots["combo_id"].to_numpy()
        self.production = (self.lots["phase"] == "production").to_numpy()
        # 量産期間の Wafer の真のずれを、Lot ごとにまとめておく（補正値を変えて何度も評価するため）
        self.prod_lots = np.flatnonzero(self.production)
        self.prod_true = [(self.true_x[self.lot_rows[lot]].astype(np.float64),
                           self.true_y[self.lot_rows[lot]].astype(np.float64)) for lot in self.prod_lots]

    def corrections(self, mapping: np.ndarray) -> np.ndarray:
        """量産期間の Lot ごとに、その時点で使う補正値（係数）を返す。"""
        lam = self.config.ewma_lambda
        state: dict[tuple[int, int], np.ndarray] = {}
        out = []
        for lot in range(len(self.lots)):
            key = (int(self.exposure[lot]), int(mapping[self.combo[lot]]))
            if self.production[lot]:
                out.append(state.get(key, np.zeros(2 * self.geo.n_fb)))
            observed = self.observed[lot]
            state[key] = observed if key not in state else lam * observed + (1 - lam) * state[key]
        return np.array(out)

    def run(self, mapping: np.ndarray) -> float:
        corrections = self.corrections(mapping)
        cx, cy = self.geo.from_coef(corrections)
        scores = [ovl_m3s(tx - cx[i], ty - cy[i]) for i, (tx, ty) in enumerate(self.prod_true)]
        return float(np.concatenate(scores).mean())

    def floor(self) -> float:
        """Wafer ごとに自分自身の係数で補正した場合（どんな FB でも届かない下限）。"""
        scores = []
        for tx, ty in self.prod_true:
            fx, fy = self.geo.from_coef(self.geo.to_coef(tx, ty))
            scores.append(ovl_m3s(tx - fx, ty - fy))
        return float(np.concatenate(scores).mean())


# ---------------------------------------------------------------------------
# 回転・反転したチャンバーの近さ
# ---------------------------------------------------------------------------
def chamber_pair_distances(features: dict, combo_id: np.ndarray) -> pd.DataFrame:
    """同じ工程のチャンバー 2 つの近さ。相手の工程をそろえた組み合わせどうしの距離を平均する。

    特徴量ごとに「別の装置どうしの平均距離」で割る。1 なら別の装置と同じくらい違う、0 に近いほど同じと見なされる。
    """
    rows = []
    for name, values in features.items():
        grid = combo_means(values, combo_id).reshape(len(DEPOSITION_NAMES), len(ANNEAL_NAMES), -1)
        pairs = []
        for chambers, axis in ((DEPOSITION_CHAMBERS, 0), (ANNEAL_CHAMBERS, 1)):
            for i in range(len(chambers)):
                for j in range(i + 1, len(chambers)):
                    a, b = chambers[i], chambers[j]
                    diff = grid[i] - grid[j] if axis == 0 else grid[:, i] - grid[:, j]
                    distance = float(np.linalg.norm(diff, axis=-1).mean())
                    if a[1] != b[1]:
                        relation = "別の装置"
                    elif a[2] == b[2]:
                        relation = "ほぼ同じ"
                    else:
                        relation = TRANSFORM_LABELS[b[2] if a[2] == "none" else a[2]]
                    pairs.append({"features": name, "pair": f"{a[0]}–{b[0]}", "relation": relation,
                                  "distance": distance})
        frame = pd.DataFrame(pairs)
        frame["relative"] = frame["distance"] / frame.loc[frame["relation"] == "別の装置", "distance"].mean()
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# 学習用の計測枚数を減らしたとき
# ---------------------------------------------------------------------------
def subsample_study(features: dict, combo_id: np.ndarray, simulator, baseline: float) -> pd.DataFrame:
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    truth = [true_group(c) for c in COMBOS]
    methods = ["num_ward", "num_kmeans", "num_local", "num_tree", "num_factor"] + DINO_METHODS
    rows = []
    for n in SUBSAMPLE_SIZES:
        for rep in range(SUBSAMPLE_REPEATS if n < SUBSAMPLE_SIZES[-1] else 1):
            picks = np.concatenate([rng.choice(np.flatnonzero(combo_id == c), n, replace=False)
                                    for c in range(N_COMBOS)])
            subset = {k: v[picks] for k, v in features.items()}
            mappings = all_mappings(subset, combo_id[picks], SUBSAMPLE_GROUPS)
            for method in methods:
                for g in SUBSAMPLE_GROUPS:
                    mapping = mappings[(method, g)]
                    rows.append({"method": method, "n_groups": g, "wafers_per_combo": n, "repeat": rep,
                                 "ari_vs_true": adjusted_rand_score(truth, mapping),
                                 "improvement_nm": baseline - simulator.run(mapping)})
        log(f"  学習枚数 {n} 枚: 完了")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
def save(fig, name: str) -> None:
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def equipment_mapping() -> np.ndarray:
    """チャンバーを区別せず、装置（D1・D2 × H1・H2）だけで分けた 4 グループ。回転・反転を無視した場合の参考。"""
    return np.array([int(d[:2] == "D2") * 2 + int(h[:2] == "H2") for d, h in COMBOS])


def plot_curves(curves: pd.DataFrame, baseline: float, true_improvement: float, equipment_improvement: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)
    panels = [("FB係数を使う手法", NUMERIC_METHODS), ("DINOv2 を使う手法（比較に FB係数＋階層 Ward も表示）",
                                                    ["num_ward"] + DINO_METHODS)]
    palette = dict(zip(NUMERIC_METHODS + DINO_METHODS, sns.color_palette("tab20", len(NUMERIC_METHODS) + 3)))
    for ax, (title, methods) in zip(axes, panels):
        for method in methods:
            part = curves[curves["method"] == method]
            ax.plot(part["n_groups"], part["improvement_nm"], marker="o", ms=3.5, color=palette[method],
                    label=METHOD_LABELS[method])
        ax.scatter([N_TRUE_GROUPS], [true_improvement], marker="*", s=180, color="black", zorder=5,
                   label="正解の12グループ（参考）")
        ax.scatter([4], [equipment_improvement], marker="X", s=110, color="dimgray", zorder=5,
                   label="装置だけで分けた4グループ（チャンバーの回転・反転を無視）")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("指定したグループ数（露光機ごと）")
        ax.set_xticks(GROUP_COUNTS[::1])
        ax.grid(alpha=0.3)
        ax.axhline(0, color="gray", lw=0.8)
        ax.legend(fontsize=7.5, loc="lower right")
    axes[0].set_ylabel("OVL の改善量 [nm]（分けない場合との差）")
    fig.suptitle(f"指定したグループ数ごとの OVL 改善量（分けない場合の OVL = {baseline:.2f}nm）")
    save(fig, "02_improvement_curves")


def plot_mappings(mappings: dict, g: int) -> None:
    names = NUMERIC_METHODS + DINO_METHODS
    matrix = np.stack([mappings[(n, g)] for n in names] + [np.array([true_group(c) for c in COMBOS])])
    labels = [METHOD_LABELS[n] for n in names] + ["正解"]
    fig, ax = plt.subplots(figsize=(15, 0.48 * len(labels) + 2))
    ax.imshow(matrix, cmap="tab20", aspect="auto", vmin=0, vmax=19)
    for i in range(len(labels)):
        for c in range(N_COMBOS):
            ax.text(c, i, str(matrix[i, c]), ha="center", va="center", fontsize=7)
    ax.set_xticks(range(N_COMBOS), COMBO_NAMES, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_title(f"組み合わせ20通りの割り当て（G={g}）。数字＝グループ番号。同じ数字のまとまりが正解と同じなら正しい分け方")
    save(fig, f"04_mappings_g{g}")


def plot_pairs(pairs: pd.DataFrame) -> None:
    order = ["ほぼ同じ", "180°回転", "左右反転", "90°回転", "別の装置"]
    labels = {"num": "FB係数", "dino_A": "DINOv2 A まとめる", "dino_B": "DINOv2 B マークごと",
              "dino_C": "DINOv2 C Shot成分に分解"}
    part = pairs.assign(features=pairs["features"].map(labels))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    sns.barplot(data=part, x="relation", y="relative", hue="features", order=order, errorbar=None, ax=ax)
    ax.axhline(1, color="gray", ls=":", lw=1)
    ax.set_xlabel("同じ工程のチャンバー2つの関係")
    ax.set_ylabel("近さ（別の装置どうしの距離＝1）")
    ax.set_title("回転・反転したチャンバーを「違う」と見分けられるか（0に近いほど同じと見なす）")
    ax.legend(fontsize=8)
    save(fig, "05_rotation_pairs")


def plot_subsample(study: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, len(SUBSAMPLE_GROUPS), figsize=(15, 4.8), sharey=True)
    for ax, g in zip(axes, SUBSAMPLE_GROUPS):
        part = study[study["n_groups"] == g]
        for method, rows in part.groupby("method", sort=False):
            mean = rows.groupby("wafers_per_combo")["improvement_nm"].mean()
            ax.plot(mean.index, mean.values, marker="o", label=METHOD_LABELS[method])
        ax.set_xscale("log")
        ax.set_xticks(SUBSAMPLE_SIZES, [str(n) for n in SUBSAMPLE_SIZES])
        ax.set_xlabel("組み合わせ 1 通りあたりの学習用の計測枚数")
        ax.set_title(f"G={g} を指定したとき")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("OVL の改善量 [nm]")
    axes[-1].legend(fontsize=7.5, loc="lower right")
    fig.suptitle(f"学習用の計測が少ないときの改善量（ランダムに選び直して {SUBSAMPLE_REPEATS} 回の平均）")
    save(fig, "06_learning_size")


# ---------------------------------------------------------------------------
def main() -> int:
    config = ProcessConfig()
    geo = Geometry(config)
    data = load()
    combo_id = data["info"]["combo_id"].to_numpy()
    counts = np.bincount(combo_id, minlength=N_COMBOS).astype(float)

    features = {"num": geo.to_coef(data["values_x"], data["values_y"]) * coef_weights(geo)}
    for view, key in DINO_FEATURES.items():
        stored = np.load(WORK_DIR / f"features_{view}.npz")[key]
        features[f"dino_{view}"] = StandardScaler().fit_transform(stored.reshape(len(stored), -1))
    num_means = combo_means(features["num"], combo_id)

    simulator = FeedbackSimulator(data, geo, config)
    baseline = simulator.run(np.zeros(N_COMBOS, dtype=int))
    floor = simulator.floor()
    true_mapping = np.array([true_group(c) for c in COMBOS])
    true_improvement = baseline - simulator.run(true_mapping)
    equipment_improvement = baseline - simulator.run(equipment_mapping())
    log(f"装置だけで分けた4グループの改善 {equipment_improvement:.3f}nm")
    log(f"分けない {baseline:.3f}nm、下限 {floor:.3f}nm、正解12グループの改善 {true_improvement:.3f}nm")

    mappings = all_mappings(features, combo_id, GROUP_COUNTS)
    rows = []
    for (method, g), mapping in mappings.items():
        score = simulator.run(mapping)
        rows.append({"method": method, "label": METHOD_LABELS[method], "n_groups": g,
                     "actual_groups": int(len(np.unique(mapping))), "ovl_nm": score,
                     "improvement_nm": baseline - score,
                     "learning_explained": explained_share(num_means, counts, mapping),
                     "ari_vs_true": adjusted_rand_score(true_mapping, mapping),
                     "mapping": " ".join(map(str, mapping))})
    curves = pd.DataFrame(rows)
    curves.to_csv(RESULT_DIR / "improvement_curves.csv", index=False)
    log("手法 × グループ数 完了")

    pairs = chamber_pair_distances(features, combo_id)
    pairs.to_csv(RESULT_DIR / "rotation_pairs.csv", index=False)
    study = subsample_study(features, combo_id, simulator, baseline)
    study.to_csv(RESULT_DIR / "learning_size_study.csv", index=False)

    plot_curves(curves, baseline, true_improvement, equipment_improvement)
    plot_mappings(mappings, N_TRUE_GROUPS)
    plot_mappings(mappings, 6)
    plot_pairs(pairs)
    plot_subsample(study)

    pivot = curves.pivot(index="method", columns="n_groups", values="improvement_nm")
    summary = {
        "baseline_ovl_nm": round(baseline, 3), "floor_ovl_nm": round(floor, 3),
        "true_12_improvement_nm": round(true_improvement, 3),
        "equipment_4_improvement_nm": round(equipment_improvement, 3),
        "all_20_improvement_nm": round(float(pivot.loc["num_ward", N_COMBOS]), 3),
        "improvement_by_g": pivot.loc[:, TABLE_GROUP_COUNTS].round(3).to_dict(orient="index"),
        "ari_at_12": curves[curves["n_groups"] == N_TRUE_GROUPS].set_index("method")["ari_vs_true"].round(3).to_dict(),
        "rotation_pairs": pairs.groupby(["features", "relation"])["relative"].mean().round(3).unstack().to_dict(
            orient="index"),
        "learning_size": study.groupby(["method", "n_groups", "wafers_per_combo"])["improvement_nm"].mean()
        .round(3).reset_index().to_dict(orient="records"),
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pivot.loc[NUMERIC_METHODS + DINO_METHODS, TABLE_GROUP_COUNTS + [N_COMBOS]].round(3).to_string())
    print(curves[curves["n_groups"] == N_TRUE_GROUPS][["method", "ari_vs_true", "actual_groups"]].to_string(index=False))
    print(pairs.groupby(["features", "relation"])["relative"].mean().round(2).unstack().to_string())
    log("完了")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
