"""手順3: 量産想定の合成 Wafer で、DINOv2 のどの特徴量がどのモード・異常傾向に反応するかを評価し、
UMAP＋HDBSCAN で異常傾向を分類できるかを確かめる。

評価の中身
  1. 読み出し（教師あり・5分割の交差検証）: 特徴量の組（画像の作り方 × 層 × トークン）ごとに、
     16モードの係数（リッジ回帰の R²）、異常傾向の種類（ロジスティック回帰の正解率・種類ごとの AUC）、ノイズの大きさを当てる
  2. 次元ごとの反応: 最終層の 384 次元それぞれと、各モード・各異常傾向の相関
  3. 場所ごとの反応: 最終層のパッチトークン（16×16）が、異常のある場所で変わるか
  4. UMAP＋HDBSCAN: 異常傾向の種類ごとにまとまるか（ARI）、強いモードでまとまっていないか

使い方: python m3_evaluate.py [--force]   （--force で読み出しの結果を計算し直す）
出力  : results/*.csv, results/summary.json, results/figures/02_*.png ～ 09_*.png
"""
from __future__ import annotations

import itertools
import json
import logging
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import normalized_mutual_info_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mixed_common import (ANOMALY_LABELS, ANOMALY_TYPES, FIGURE_DIR, RESULT_DIR, SYNTH_DIR, WORK_DIR, MixedConfig,
                          build_operator, fit_matrix, mode_names)

sys.path.insert(0, str(SYNTH_DIR))
import step3_evaluate  # noqa: E402
from step3_evaluate import cluster, embed, log, score  # noqa: E402
from m2_extract import LAYERS, PASSES  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
step3_evaluate.CACHE_DIR = WORK_DIR / "embeddings"

N_FOLDS = 5
SEED = 0
RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1000.0]
LOGISTIC_C = 0.1
MAX_DIMS_BEFORE_PCA = 400        # これより次元が多い特徴量は、ロジスティック回帰の前に主成分分析で縮める
PCA_DIMS_FOR_LOGISTIC = 128
STRONG_COEF_NM = 2.0             # 符号の正解率は、係数の大きさがこれ以上の Wafer だけで数える
CORRELATION_THRESHOLD = 0.3      # 次元ごとの反応で「反応している」とみなす相関の大きさ
TOP_DIMS_PER_FACTOR = 3
UMAP_PARAMS = {"n_neighbors": 30, "min_dist": 0.0, "n_components": 10, "metric": "euclidean", "pre_pca": True}
HDBSCAN_GRID = {"min_cluster_size": [100, 200, 400, 700], "min_samples": [5, 10],
                "cluster_selection_method": ["eom", "leaf"]}
RATIO_BINS = [0, 0.2, 0.4, 0.7, 1.0, np.inf]
PASS_LABELS = {"raw_s0": "測定値・平滑化なし", "raw_s8": "測定値・σ8", "raw_s24": "測定値・σ24",
               "resid_s8": "Zernike残差・σ8"}
TOKEN_LABELS = {"cls": "CLS", "patch": "パッチ平均", "reg_mean": "register平均"}


# ---------------------------------------------------------------------------
# 特徴量の組を集める
# ---------------------------------------------------------------------------
def handmade_features(config: MixedConfig) -> dict[str, np.ndarray]:
    """比較用: Zernike 係数の当てはめ（Z1～Z16 × X・Y）と、残差の場所ごとの大きさ。"""
    data = np.load(WORK_DIR / "mixed.npz")
    points = data["points"]
    _, pseudo_inverse = fit_matrix(points, config)
    fitted = np.hstack([data["meas_x"] @ pseudo_inverse.T, data["meas_y"] @ pseudo_inverse.T])
    rho = np.hypot(points[:, 0], points[:, 1]) / config.base.wafer_radius_mm
    theta = np.arctan2(points[:, 1], points[:, 0])
    regions = []  # 内側・外側 × 8方位の扇形
    for ring in (rho < 0.7, rho >= 0.7):
        for sector in range(8):
            regions.append(ring & (np.floor((theta + np.pi) / (np.pi / 4)).astype(int) % 8 == sector))
    residual_rms = np.stack([np.sqrt(np.mean(data[f"residual_{c}"][:, mask] ** 2, axis=1))
                             for c in "xy" for mask in regions], axis=1)
    overall = residual_rms.mean(1, keepdims=True)
    # 符号がランダムな傾向も線形の判定で拾えるよう係数の絶対値も入れ、残差は Wafer 全体の大きさ（≒ノイズ）で割って形だけにする
    coefficients = np.hstack([fitted, np.abs(fitted)])
    return {"Zernike当てはめ": coefficients,
            "Zernike当てはめ＋残差の場所別RMS": np.hstack([coefficients, residual_rms / overall, overall])}


def load_feature_sets(config: MixedConfig) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    sets, rows = {}, []
    for pass_name in PASSES:
        stored = np.load(WORK_DIR / f"features_{pass_name}.npz")
        n_reg = sum(1 for key in stored.files if key.startswith("reg"))
        for layer in LAYERS:
            for token in ("cls", "patch"):
                name = f"{pass_name}|{token}|L{layer + 1}"
                sets[name] = stored[f"{token}_L{layer + 1}"]
                rows.append({"name": name, "pass": pass_name, "token": token, "layer": layer + 1})
        sets[f"{pass_name}|reg_mean|L12"] = np.mean([stored[f"reg{r}"] for r in range(n_reg)], axis=0)
        rows.append({"name": f"{pass_name}|reg_mean|L12", "pass": pass_name, "token": "reg_mean", "layer": 12})
        for r in range(n_reg):
            sets[f"{pass_name}|reg{r}|L12"] = stored[f"reg{r}"]
            rows.append({"name": f"{pass_name}|reg{r}|L12", "pass": pass_name, "token": f"reg{r}", "layer": 12})
        sets[f"{pass_name}|pixels|-"] = stored["small"]
        rows.append({"name": f"{pass_name}|pixels|-", "pass": pass_name, "token": "pixels", "layer": 0})
    for name, values in handmade_features(config).items():
        sets[name] = values
        rows.append({"name": name, "pass": "handmade", "token": name, "layer": 0})
    return sets, pd.DataFrame(rows)


def display_name(name: str) -> str:
    if "|" not in name:
        return name
    if name.endswith("|ノイズ除去"):
        return display_name(name[: -len("|ノイズ除去")]) + "（ノイズの大きさを除去）"
    pass_name, token, layer = name.split("|")
    token_label = {"pixels": "縮小画像の画素"}.get(token, TOKEN_LABELS.get(token, token))
    layer_label = "" if layer == "-" else f" {layer}"
    return f"{PASS_LABELS[pass_name]}｜{token_label}{layer_label}"


# ---------------------------------------------------------------------------
# 1. 読み出し
# ---------------------------------------------------------------------------
def probe(features: np.ndarray, answer: pd.DataFrame, names: list[str]) -> dict:
    coef_columns = [f"coef_{n}" for n in names]
    targets = answer[coef_columns + ["noise_sd_nm"]].to_numpy()
    folds = KFold(N_FOLDS, shuffle=True, random_state=SEED)
    best_r2 = np.full(targets.shape[1], -np.inf)
    best_prediction = np.zeros_like(targets)
    for alpha in RIDGE_ALPHAS:
        prediction = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=alpha)), features, targets, cv=folds)
        r2 = 1 - ((prediction - targets) ** 2).sum(0) / ((targets - targets.mean(0)) ** 2).sum(0)
        better = r2 > best_r2
        best_r2[better] = r2[better]
        best_prediction[:, better] = prediction[:, better]
    result = {f"R2_{n}": best_r2[i] for i, n in enumerate(names)}
    result["R2_noise"] = best_r2[-1]
    for i, n in enumerate(names):  # 強く入っているモードの符号が合っているか
        strong = np.abs(targets[:, i]) >= STRONG_COEF_NM
        result[f"sign_{n}"] = float(np.mean(np.sign(best_prediction[strong, i]) == np.sign(targets[strong, i])))

    steps = [StandardScaler()]
    if features.shape[1] > MAX_DIMS_BEFORE_PCA:
        steps.append(PCA(PCA_DIMS_FOR_LOGISTIC, random_state=SEED))
    steps.append(LogisticRegression(C=LOGISTIC_C, max_iter=3000))
    truth = answer["anomaly_id"].to_numpy()
    probability = cross_val_predict(make_pipeline(*steps), features, truth,
                                    cv=StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED),
                                    method="predict_proba")
    predicted = probability.argmax(1)
    result["anomaly_accuracy"] = float(np.mean(predicted == truth))
    for k, kind in enumerate(ANOMALY_TYPES):
        result[f"AUC_{kind}"] = roc_auc_score(truth == k, probability[:, k])
    ratio = answer["anomaly_to_zernike"].to_numpy()
    bins = pd.cut(ratio, RATIO_BINS, right=False)
    for interval in bins.categories:  # 異常の強さ（Zernike に対する比）ごとの正解率（異常ありの Wafer だけ）
        mask = (bins == interval) & (truth != 0)
        result[f"acc_ratio_{interval.left:g}-{interval.right:g}"] = float(np.mean(predicted[mask] == truth[mask]))
    return result


def run_probes(sets: dict[str, np.ndarray], catalog: pd.DataFrame, answer: pd.DataFrame, names: list[str],
               force: bool) -> pd.DataFrame:
    path = RESULT_DIR / "probe_results.csv"
    done = pd.read_csv(path) if path.exists() and not force else pd.DataFrame()
    done = done.drop(columns=[c for c in catalog.columns if c != "name" and c in done.columns])  # 一覧の列は付け直す
    rows = done.to_dict("records")
    finished = set(done["name"]) if len(done) else set()
    for name, features in sets.items():
        if name in finished:
            continue
        row = {"name": name, **probe(features, answer, names)}
        rows.append(row)
        log(f"  読み出し {name}: Zernike R² 平均 {np.mean([row[f'R2_{n}'] for n in names]):.3f} / "
            f"異常の正解率 {row['anomaly_accuracy']:.3f}")
        pd.DataFrame(rows).to_csv(path, index=False)  # 途中で止まっても続きから計算できるように
    return catalog.merge(pd.DataFrame(rows), on="name")


# ---------------------------------------------------------------------------
# 2. 次元ごとの反応
# ---------------------------------------------------------------------------
def factor_table(answer: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    factors = {n: answer[f"coef_{n}"] for n in names}
    for kind in ANOMALY_TYPES[1:]:
        factors[ANOMALY_LABELS[kind]] = (answer["anomaly_type"] == kind).astype(float)
    factors["ノイズの大きさ"] = answer["noise_sd_nm"]
    return pd.DataFrame(factors)


def dimension_correlation(features: np.ndarray, factors: pd.DataFrame) -> pd.DataFrame:
    standardized = (features - features.mean(0)) / (features.std(0) + 1e-12)
    targets = factors.to_numpy()
    targets = (targets - targets.mean(0)) / targets.std(0)
    correlation = standardized.T @ targets / len(features)  # (次元, 要因) のピアソン相関
    return pd.DataFrame(correlation, columns=factors.columns)


# ---------------------------------------------------------------------------
# 3. 場所ごとの反応
# ---------------------------------------------------------------------------
def spatial_response(pass_name: str, answer: pd.DataFrame, names: list[str], config: MixedConfig) -> dict:
    """異常なしの Wafer で「Zernike 係数 → パッチトークン」を学習し、その予測から外れた分を反応とみなす。"""
    stored = np.load(WORK_DIR / f"patch_tokens_{pass_name}.npz")
    tokens = stored["tokens"].astype(np.float32)          # (n, 256, 384)
    index = stored["index"]
    part = answer.iloc[index].reset_index(drop=True)
    inputs = part[[f"coef_{n}" for n in names] + ["offset_x_nm", "offset_y_nm", "noise_sd_nm"]].to_numpy()
    none = np.flatnonzero(part["anomaly_type"] == "none")
    rng = np.random.default_rng(SEED)
    rng.shuffle(none)
    train, held_none = none[: int(len(none) * 0.8)], none[int(len(none) * 0.8):]
    flat = tokens.reshape(len(tokens), -1)
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(inputs[train], flat[train])
    deviation = np.linalg.norm((flat - model.predict(inputs)).reshape(tokens.shape), axis=2)  # (n, 256)
    baseline = deviation[held_none].mean(0)
    response = deviation / baseline                          # 1 なら異常なしと同じ

    data = np.load(WORK_DIR / "mixed.npz")
    op = build_operator(data["points"], config.base.image_size, config.base.wafer_radius_mm, "linear")
    size, grid = config.base.image_size, int(np.sqrt(tokens.shape[1]))
    patch = size // grid
    truth_maps, correlations = [], []
    for row, wafer in enumerate(index):
        magnitude = np.hypot(op.matrix @ data["anomaly_x"][wafer], op.matrix @ data["anomaly_y"][wafer]).reshape(size, size)
        pooled = magnitude.reshape(grid, patch, grid, patch).mean(axis=(1, 3)).ravel()
        truth_maps.append(pooled)
        if part["anomaly_type"][row] != "none" and pooled.std() > 0:
            correlations.append({"anomaly_type": part["anomaly_type"][row],
                                 "spatial_correlation": np.corrcoef(pooled, response[row])[0, 1]})
    return {"part": part, "response": response, "truth": np.array(truth_maps), "held_none": held_none,
            "correlation": pd.DataFrame(correlations), "grid": grid}


# ---------------------------------------------------------------------------
# 4. UMAP＋HDBSCAN
# ---------------------------------------------------------------------------
def clustering(name: str, features: np.ndarray, answer: pd.DataFrame) -> tuple[list[dict], np.ndarray, np.ndarray]:
    truth = answer["anomaly_id"].to_numpy()
    dominant = pd.factorize(answer["dominant_mode"])[0]
    embedding = embed(f"mixed|{name}", features, UMAP_PARAMS)
    rows, best_labels, best_ari = [], None, -np.inf
    keys = list(HDBSCAN_GRID)
    for values in itertools.product(*HDBSCAN_GRID.values()):
        params = dict(zip(keys, values))
        labels = cluster(embedding, params)
        row = {"features": name, **params, **score(labels, truth)}
        noise = labels == -1
        row["NMI_dominant_mode"] = normalized_mutual_info_score(dominant[~noise], labels[~noise]) if (~noise).any() else np.nan
        rows.append(row)
        if row["ARI"] > best_ari:
            best_ari, best_labels = row["ARI"], labels
    return rows, best_labels, embedding


def remove_noise_level(features: np.ndarray) -> np.ndarray:
    """特徴量から「Wafer ごとのノイズの大きさ」で説明できる分を引く。

    ノイズの大きさは正解を使わずに、Zernike 残差の RMS（対数とその2乗）で代用する（ノイズの標準偏差との相関 0.88）。
    """
    data = np.load(WORK_DIR / "mixed.npz")
    log_rms = np.log(np.sqrt(np.mean(data["residual_x"] ** 2 + data["residual_y"] ** 2, axis=1)))
    design = np.column_stack([np.ones_like(log_rms), log_rms, log_rms ** 2])
    coefficients, *_ = np.linalg.lstsq(design, features, rcond=None)
    return features - design @ coefficients


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_probe_heatmap(results: pd.DataFrame, names: list[str]) -> None:
    rows = [f"{p}|{t}|L12" for p in PASSES for t in ("cls", "patch", "reg_mean")]
    rows += [f"{p}|pixels|-" for p in ("raw_s8", "resid_s8")] + ["Zernike当てはめ", "Zernike当てはめ＋残差の場所別RMS"]
    table = results.set_index("name").loc[rows]
    left = table[[f"R2_{n}" for n in names] + ["R2_noise"]]
    left.columns = names + ["ノイズ"]
    right = table[[f"AUC_{k}" for k in ANOMALY_TYPES[1:]] + ["anomaly_accuracy"]]
    right.columns = [ANOMALY_LABELS[k] for k in ANOMALY_TYPES[1:]] + ["7種の正解率"]
    labels = [display_name(n) for n in rows]
    fig, axes = plt.subplots(1, 2, figsize=(22, 0.42 * len(rows) + 2), gridspec_kw={"width_ratios": [17, 7.5]})
    sns.heatmap(left.clip(lower=0), ax=axes[0], annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1,
                yticklabels=labels, cbar_kws={"label": "R²"}, annot_kws={"fontsize": 7})
    axes[0].set_title("Zernike モードの係数をどれだけ当てられるか（リッジ回帰の R²）")
    sns.heatmap(right, ax=axes[1], annot=True, fmt=".2f", cmap="magma", vmin=0.5, vmax=1, yticklabels=False,
                cbar_kws={"label": "AUC / 正解率"}, annot_kws={"fontsize": 7})
    axes[1].set_title("異常傾向をどれだけ見分けられるか（AUC）")
    for ax in axes:
        ax.tick_params(axis="x", rotation=60)
    save(fig, "02_probe_heatmap")


def plot_layer_trend(results: pd.DataFrame, names: list[str]) -> None:
    table = results[results["token"].isin(["cls", "patch"])].copy()
    table["Zernike R² 平均"] = table[[f"R2_{n}" for n in names]].mean(1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for (pass_name, token), part in table.groupby(["pass", "token"], sort=False):
        part = part.sort_values("layer")
        style = "-" if token == "cls" else "--"
        label = f"{PASS_LABELS[pass_name]}｜{TOKEN_LABELS[token]}"
        color = f"C{list(PASSES).index(pass_name)}"
        axes[0].plot(part["layer"], part["Zernike R² 平均"], style, marker="o", color=color, label=label)
        axes[1].plot(part["layer"], part["anomaly_accuracy"], style, marker="o", color=color, label=label)
    axes[0].set_title("Zernike 係数の当てやすさ（16モードの R² の平均）")
    axes[1].set_title("異常傾向7種の正解率（ロジスティック回帰）")
    for ax in axes:
        ax.set_xlabel("層（12が最終層）")
        ax.set_xticks([l + 1 for l in LAYERS])
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower right")
    save(fig, "03_layer_trend")


def plot_tokens(results: pd.DataFrame, names: list[str], pass_name: str) -> None:
    tokens = ["cls", "patch", "reg_mean", "reg0", "reg1", "reg2", "reg3"]
    table = results[(results["pass"] == pass_name) & (results["layer"] == 12) & results["token"].isin(tokens)]
    table = table.set_index("token").loc[tokens]
    columns = [f"R2_{n}" for n in names] + [f"AUC_{k}" for k in ANOMALY_TYPES[1:]]
    values = table[columns]
    values.columns = names + [ANOMALY_LABELS[k] for k in ANOMALY_TYPES[1:]]
    values.index = ["CLS", "パッチ平均", "register平均", "register 1", "register 2", "register 3", "register 4"]
    fig, ax = plt.subplots(figsize=(15, 3.8))
    sns.heatmap(values.clip(lower=0), ax=ax, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1,
                annot_kws={"fontsize": 7}, cbar_kws={"label": "R²（モード） / AUC（異常）"})
    ax.axvline(len(names), color="white", lw=3)
    ax.set_title(f"最終層のトークンごとの反応（{PASS_LABELS[pass_name]}）。左16列は係数の R²、右6列は異常の AUC")
    ax.tick_params(axis="x", rotation=60)
    save(fig, "04_token_comparison")


def plot_dimensions(correlation: pd.DataFrame, title: str, name: str) -> pd.DataFrame:
    absolute = correlation.abs()
    picked = []
    for factor in absolute.columns:
        for dim in absolute[factor].sort_values(ascending=False).index[:TOP_DIMS_PER_FACTOR]:
            if dim not in picked:
                picked.append(dim)
    fig, axes = plt.subplots(1, 2, figsize=(18, 0.2 * len(picked) + 2.5), gridspec_kw={"width_ratios": [4, 1.3]})
    sns.heatmap(correlation.loc[picked], ax=axes[0], cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                yticklabels=[f"次元{d}" for d in picked], cbar_kws={"label": "相関"})
    axes[0].set_title(f"{title}：要因ごとに相関の大きい次元（上位{TOP_DIMS_PER_FACTOR}個ずつ）")
    axes[0].tick_params(axis="x", rotation=60)
    axes[0].tick_params(axis="y", labelsize=6)
    shared = (absolute >= CORRELATION_THRESHOLD).sum(1)
    counts = shared.value_counts().sort_index()
    axes[1].bar(counts.index, counts.values, color="C0")
    axes[1].set_xticks(counts.index)
    axes[1].set_xlabel(f"|相関| ≥ {CORRELATION_THRESHOLD} の要因の数")
    axes[1].set_ylabel("次元の数（384次元中）")
    axes[1].set_title("1つの次元がいくつの要因に反応するか")
    save(fig, name)
    summary = pd.DataFrame({"max_abs_correlation": absolute.max(), "best_dimension": absolute.idxmax(),
                            "n_dims_over_threshold": (absolute >= CORRELATION_THRESHOLD).sum()})
    return summary


def plot_spatial(results: dict[str, dict], name: str) -> None:
    kinds = ANOMALY_TYPES[1:]
    examples = 2
    passes = list(results)
    columns = 1 + len(passes)
    fig, axes = plt.subplots(len(kinds), columns * examples, figsize=(2.1 * columns * examples, 2.2 * len(kinds)))
    for row, kind in enumerate(kinds):
        part = results[passes[0]]["part"]
        candidates = np.flatnonzero(part["anomaly_type"] == kind)
        order = candidates[np.argsort(-part["anomaly_to_zernike"].to_numpy()[candidates])]
        picks = [order[len(order) // 4], order[len(order) // 2]]  # 強めと中くらいの例
        for k, wafer in enumerate(picks):
            grid = results[passes[0]]["grid"]
            ax = axes[row, k * columns]
            ax.imshow(results[passes[0]]["truth"][wafer].reshape(grid, grid), cmap="Greys")
            if row == 0:
                ax.set_title("異常傾向の大きさ", fontsize=9)
            ax.set_xlabel(f"比 {part['anomaly_to_zernike'][wafer]:.2f}", fontsize=8)
            for p, pass_name in enumerate(passes):
                ax = axes[row, k * columns + 1 + p]
                ax.imshow(results[pass_name]["response"][wafer].reshape(grid, grid), cmap="inferno", vmin=0.8, vmax=1.8)
                if row == 0:
                    ax.set_title(f"反応：{PASS_LABELS[pass_name]}", fontsize=9)
        axes[row, 0].set_ylabel(ANOMALY_LABELS[kind], fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("最終層のパッチトークン（16×16）が、Zernike の混合からの予測よりどれだけ外れたか（1＝異常なしと同じ）",
                 fontsize=12, y=1.0)
    fig.tight_layout()
    save(fig, name)


def plot_ratio(results: pd.DataFrame, rows: list[str]) -> None:
    columns = [c for c in results.columns if c.startswith("acc_ratio_")]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name in rows:
        values = results.set_index("name").loc[name, columns]
        ax.plot(range(len(columns)), values, marker="o", label=display_name(name))
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels([c.replace("acc_ratio_", "").replace("-inf", "以上") for c in columns])
    ax.set_xlabel("異常の強さ（異常の RMS ÷ Zernike 混合の RMS）")
    ax.set_ylabel("異常傾向の正解率（異常ありの Wafer）")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("異常が弱いほど見分けにくい")
    save(fig, "09_ratio_accuracy")


def plot_umap2d(name: str, features: np.ndarray, answer: pd.DataFrame, labels: np.ndarray, filename: str) -> None:
    embedding = embed(f"mixed2d|{name}", features, {**UMAP_PARAMS, "n_components": 2})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for k, kind in enumerate(ANOMALY_TYPES):
        mask = answer["anomaly_id"].to_numpy() == k
        axes[0].scatter(embedding[mask, 0], embedding[mask, 1], s=2, alpha=0.5, label=ANOMALY_LABELS[kind])
    axes[0].legend(markerscale=6, fontsize=8)
    axes[0].set_title("色＝正解の異常傾向")
    noise = labels == -1
    axes[1].scatter(embedding[noise, 0], embedding[noise, 1], s=2, c="lightgray")
    axes[1].scatter(embedding[~noise, 0], embedding[~noise, 1], s=2, c=labels[~noise], cmap="tab20")
    axes[1].set_title("色＝HDBSCAN のクラスタ（灰色はノイズ）")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"UMAP 2次元（{display_name(name)}）")
    save(fig, filename)


def plot_contingency(labels: np.ndarray, answer: pd.DataFrame, name: str) -> None:
    table = pd.crosstab(answer["anomaly_label"], np.where(labels == -1, "ノイズ", labels.astype(str)))
    table = table.loc[[ANOMALY_LABELS[k] for k in ANOMALY_TYPES]]
    fig, ax = plt.subplots(figsize=(min(1 + 0.6 * table.shape[1], 20), 4.5))
    sns.heatmap(table, annot=True, fmt="d", cmap="Blues", ax=ax, annot_kws={"fontsize": 7})
    ax.set_xlabel("クラスタ")
    ax.set_ylabel("正解の異常傾向")
    ax.set_title(f"正解とクラスタの対応（{display_name(name)}）")
    save(fig, "08_contingency")


# ---------------------------------------------------------------------------
def main() -> int:
    force = "--force" in sys.argv
    step3_evaluate.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    config = MixedConfig()
    names = mode_names(config)
    answer = pd.read_csv(RESULT_DIR / "answer_key.csv")
    sets, catalog = load_feature_sets(config)

    # 1. 読み出し
    results = run_probes(sets, catalog, answer, names, force)
    results.to_csv(RESULT_DIR / "probe_results.csv", index=False)
    results["Zernike_R2_mean"] = results[[f"R2_{n}" for n in names]].mean(1)
    plot_probe_heatmap(results, names)
    plot_layer_trend(results, names)
    dino = results[~results["pass"].isin(["handmade"]) & (results["token"] != "pixels")]
    best_zernike = dino.loc[dino["Zernike_R2_mean"].idxmax(), "name"]
    best_anomaly = dino.loc[dino["anomaly_accuracy"].idxmax(), "name"]
    log(f"Zernike に一番強い特徴量: {best_zernike} / 異常に一番強い特徴量: {best_anomaly}")
    plot_tokens(results, names, best_anomaly.split("|")[0])
    sign = results.set_index("name")[[f"sign_{n}" for n in names]]
    sign.to_csv(RESULT_DIR / "sign_accuracy_strong_modes.csv")

    # 2. 次元ごとの反応（最終層の CLS とパッチ平均）
    factors = factor_table(answer, names)
    dimension_summary = []
    for token in ("cls", "patch"):
        for pass_name in ("raw_s8", "resid_s8"):
            key = f"{pass_name}|{token}|L12"
            correlation = dimension_correlation(sets[key], factors)
            correlation.to_csv(RESULT_DIR / f"dimension_correlation_{pass_name}_{token}.csv", index_label="dimension")
            if pass_name == "raw_s8":
                summary = plot_dimensions(correlation, display_name(key), f"05_dimensions_{token}")
            else:
                absolute = correlation.abs()
                summary = pd.DataFrame({"max_abs_correlation": absolute.max(), "best_dimension": absolute.idxmax(),
                                        "n_dims_over_threshold": (absolute >= CORRELATION_THRESHOLD).sum()})
            dimension_summary.append(summary.assign(features=key))
    dimension_summary = pd.concat(dimension_summary).rename_axis("factor").reset_index()
    dimension_summary.to_csv(RESULT_DIR / "dimension_summary.csv", index=False)

    # 3. 場所ごとの反応
    spatial = {p: spatial_response(p, answer, names, config) for p in ("raw_s8", "resid_s8")}
    plot_spatial(spatial, "06_spatial_response")
    spatial_table = pd.concat([s["correlation"].assign(features=p) for p, s in spatial.items()])
    spatial_summary = spatial_table.groupby(["features", "anomaly_type"])["spatial_correlation"].median().unstack(0)
    spatial_summary.to_csv(RESULT_DIR / "spatial_correlation.csv")
    log("場所ごとの反応と異常の場所の相関（中央値）:\n" + spatial_summary.round(3).to_string())

    # 4. UMAP＋HDBSCAN
    candidates = list(dict.fromkeys([f"{p}|cls|L12" for p in PASSES] + [f"{p}|patch|L12" for p in PASSES]
                                    + [best_anomaly, "resid_s8|pixels|-", "Zernike当てはめ",
                                       "Zernike当てはめ＋残差の場所別RMS"]))
    for key in ("resid_s8|cls|L12", "resid_s8|patch|L6"):  # ノイズの大きさを除いた版
        sets[f"{key}|ノイズ除去"] = remove_noise_level(sets[key])
        candidates.append(f"{key}|ノイズ除去")
    grid_rows, best = [], {}
    for name in candidates:
        rows, labels, _ = clustering(name, sets[name], answer)
        grid_rows += rows
        best[name] = labels
        top = max(rows, key=lambda r: r["ARI"])
        log(f"  クラスタ {name}: ARI {top['ARI']:.3f} / 正解率 {top['majority_accuracy']:.3f} / "
            f"ノイズ {top['noise_fraction']:.2f} / クラスタ {top['n_clusters']} / 強いモードとのNMI {top['NMI_dominant_mode']:.3f}")
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(RESULT_DIR / "hdbscan_grid.csv", index=False)
    best_rows = grid.loc[grid.groupby("features")["ARI"].idxmax()].set_index("features").loc[candidates].reset_index()
    best_rows.to_csv(RESULT_DIR / "clustering_best.csv", index=False)
    dino_rows = best_rows[best_rows["features"].str.contains(r"\|") & ~best_rows["features"].str.contains("pixels")]  # DINOv2 の中で最良
    best_cluster = dino_rows.loc[dino_rows["ARI"].idxmax(), "features"]
    plot_umap2d(best_cluster, sets[best_cluster], answer, best[best_cluster], "07_umap2d_best")
    plot_umap2d("raw_s24|cls|L12", sets["raw_s24|cls|L12"], answer, best["raw_s24|cls|L12"], "07_umap2d_raw_s24")
    plot_contingency(best[best_cluster], answer, best_cluster)
    plot_ratio(results, [best_anomaly, "raw_s24|cls|L12", "Zernike当てはめ＋残差の場所別RMS"])

    summary = {
        "n_wafers": len(answer), "n_modes_mixed": answer["n_modes_mixed"].value_counts().sort_index().to_dict(),
        "best_zernike_features": best_zernike, "best_anomaly_features": best_anomaly,
        "best_cluster_features": best_cluster,
        "probe": results.set_index("name")[["Zernike_R2_mean", "R2_noise", "anomaly_accuracy"]].round(4).to_dict("index"),
        "clustering": best_rows[["features", "ARI", "majority_accuracy", "noise_fraction", "n_clusters",
                                 "NMI_dominant_mode", "min_cluster_size", "min_samples",
                                 "cluster_selection_method"]].round(4).to_dict("records"),
        "spatial_correlation_median": spatial_summary.round(4).to_dict(),
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                             encoding="utf-8")
    log("完了")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
