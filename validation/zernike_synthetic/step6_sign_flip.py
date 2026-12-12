"""手順6（追加検証）: 符号だけが違うモード（+X:Z5 と −X:Z5 など）を、DINOv2 → UMAP → HDBSCAN で見分けられるか。

Zernike の一部のモードは、符号を反転すると Wafer の面内傾向が回転や鏡像（裏返し）として現れる。
DINOv2 は学習時に左右反転した画像も使っているため、左右の鏡像になる符号の違いを見分けにくい可能性がある。

16モード × 符号2通り = 32クラス、各150枚（合計4,800枚）。係数・ノイズ・じゃまな成分・正規化は本検証と同じ。
UMAP・HDBSCAN は本検証の推奨条件（HDBSCAN の min_cluster_size だけは1クラスの枚数に合わせて60）。

出力: results/sign_flip_symmetry.csv, sign_flip_clustering.csv, sign_flip_pair_accuracy.csv,
      figures/15_sign_flip_examples.png, figures/16_sign_flip_accuracy.png
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import step3_evaluate
from common import RESULT_DIR, WORK_DIR, SynthConfig, build_operator, fringe_zernike, make_layout, render_uint8
from step2_extract import BATCH_SIZE, IMAGENET_MEAN, IMAGENET_STD, load_dinov2, select_device
from step3_evaluate import FIGURE_DIR, ZERNIKE_FIT_TERMS, cluster, embed, log, save, score

WAFERS_PER_CLASS = 150
SIGN_FLIP_SEED = 777  # 本検証（seed 20261211）とは別の乱数で作る
SMOOTH_SIGMAS_PX = [0, 24]
MAIN_SIGMA_PX = 24
KNN_NEIGHBORS = 10
LOGISTIC_C = 0.1
UMAP_PARAMS = {"n_neighbors": 30, "min_dist": 0.0, "n_components": 10, "metric": "euclidean", "pre_pca": True}
HDBSCAN_PARAMS = {"min_cluster_size": 60, "min_samples": 5, "cluster_selection_method": "leaf"}
SIGN_DIR = WORK_DIR / "sign_flip"
SYMMETRY_TOLERANCE = 1e-9


# ---------------------------------------------------------------------------
# 1. 符号の反転が、どんな見た目の変化に当たるか（式で確かめる）
# ---------------------------------------------------------------------------
def symmetry_table(indices: list[int]) -> pd.DataFrame:
    """−Z(x, y) が Z を回転・鏡像したものと一致するかを、格子上の値で調べる。"""
    grid = np.linspace(-1, 1, 41)
    x, y = np.meshgrid(grid, grid)
    transforms = {
        "左右の鏡像": lambda j: fringe_zernike(j, -x, y),
        "上下の鏡像": lambda j: fringe_zernike(j, x, -y),
        "90°回転": lambda j: fringe_zernike(j, -y, x),
        "180°回転": lambda j: fringe_zernike(j, -x, -y),
    }
    rows = []
    for j in indices:
        flipped = -fringe_zernike(j, x, y)
        row = {"z": j}
        for name, make in transforms.items():
            row[name] = bool(np.max(np.abs(make(j) - flipped)) < SYMMETRY_TOLERANCE)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. 符号違いの32クラスを作る
# ---------------------------------------------------------------------------
def generate(config: SynthConfig) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SIGN_FLIP_SEED)
    points = make_layout(config)[["Mark_PosX", "Mark_PosY"]].to_numpy()
    u, v = points[:, 0] / config.wafer_radius_mm, points[:, 1] / config.wafer_radius_mm
    basis = {j: fringe_zernike(j, u, v) for j in config.zernike_indices}
    rows, meas_x, meas_y = [], [], []
    class_id = 0
    for component in ("X", "Y"):
        for j in config.zernike_indices:
            for sign in (+1, -1):
                for _ in range(WAFERS_PER_CLASS):
                    field = {"X": np.zeros(len(points)), "Y": np.zeros(len(points))}
                    for comp in field:  # じゃまな成分（全モードに小さな係数）とずれ
                        for k in config.zernike_indices:
                            field[comp] += rng.normal(0, config.nuisance_sd_nm) * basis[k]
                        field[comp] += rng.normal(0, config.offset_sd_nm)
                    amplitude = rng.uniform(*config.amplitude_range_nm)
                    field[component] += sign * amplitude * basis[j]
                    noise_sd = rng.uniform(*config.noise_sd_range_nm)
                    meas_x.append(field["X"] + rng.normal(0, noise_sd, len(points)))
                    meas_y.append(field["Y"] + rng.normal(0, noise_sd, len(points)))
                    rows.append({"class_id": class_id, "component": component, "z": j, "sign": sign,
                                 "mode": f"{component}:Z{j}",
                                 "snr": amplitude * np.sqrt(np.mean(basis[j] ** 2)) / noise_sd})
                class_id += 1
    return pd.DataFrame(rows), np.array(meas_x), np.array(meas_y), points


# ---------------------------------------------------------------------------
# 3. DINOv2 の特徴量（元の画像・左右反転・90°回転）
# ---------------------------------------------------------------------------
def extract(name: str, model, device, op, meas_x, meas_y, norm, config: SynthConfig, sigma: float,
            mirror: bool = False, rotate: bool = False, flip_ud: bool = False) -> dict[str, np.ndarray]:
    path = SIGN_DIR / f"features_{name}.npz"
    if path.exists():
        return dict(np.load(path))
    cls_list, patch_list = [], []
    with torch.inference_mode():
        for start in range(0, len(meas_x), BATCH_SIZE):
            batch = []
            for i in range(start, min(start + BATCH_SIZE, len(meas_x))):
                image = render_uint8(op, meas_x[i], meas_y[i], norm, config.valid_pixel_min, sigma)
                tensor = torch.from_numpy(image.astype(np.float32) / 255).permute(2, 0, 1)
                if rotate:
                    tensor = torch.rot90(tensor, 1, dims=[1, 2])
                if mirror:
                    tensor = torch.flip(tensor, dims=[2])  # 左右反転
                if flip_ud:
                    tensor = torch.flip(tensor, dims=[1])  # 上下反転
                batch.append((tensor - IMAGENET_MEAN) / IMAGENET_STD)
            result = model.forward_features(torch.stack(batch).to(device))
            cls_list.append(result["x_norm_clstoken"].float().cpu().numpy())
            patch_list.append(result["x_norm_patchtokens"].float().mean(1).cpu().numpy())
    features = {"cls": np.concatenate(cls_list), "patch_mean": np.concatenate(patch_list)}
    np.savez(path, **features)
    log(f"  特徴量を保存: {path.name}")
    return features


# ---------------------------------------------------------------------------
# 4. 評価
# ---------------------------------------------------------------------------
def sign_accuracy(features: np.ndarray, answer: pd.DataFrame) -> pd.DataFrame:
    """同じモードの + と − だけを取り出し、符号を当てる（5分割の交差検証）。

    近い10枚の多数決（kNN）は「距離で近いものが同じ符号か」を見るので、教師なしの UMAP・HDBSCAN に近い。
    ロジスティック回帰は正解を使って学ぶので、「特徴量に符号の情報が残っているか」を見る。
    """
    rows = []
    for mode, part in answer.groupby("mode", sort=False):
        idx = part.index.to_numpy()
        target = part["sign"].to_numpy()
        folds = StratifiedKFold(5, shuffle=True, random_state=0)
        knn = cross_val_predict(make_pipeline(StandardScaler(), KNeighborsClassifier(KNN_NEIGHBORS)),
                                features[idx], target, cv=folds)
        logistic = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=LOGISTIC_C)),
                                     features[idx], target, cv=folds)
        rows.append({"mode": mode, "knn_sign_acc": (knn == target).mean(),
                     "logistic_sign_acc": (logistic == target).mean()})
    return pd.DataFrame(rows)


def merged_pairs(labels: np.ndarray, answer: pd.DataFrame) -> int:
    """+ と − の多数派のクラスタが同じになったモードの数（16組のうち）。"""
    count = 0
    for _, part in answer.groupby("mode", sort=False):
        plus = labels[part.index[part["sign"] > 0]]
        minus = labels[part.index[part["sign"] < 0]]
        if (plus >= 0).any() and (minus >= 0).any():
            count += int(np.bincount(plus[plus >= 0]).argmax() == np.bincount(minus[minus >= 0]).argmax())
    return count


def evaluate(name: str, features: np.ndarray, answer: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    truth = answer["class_id"].to_numpy()
    labels = cluster(embed(f"sign_flip_{name}", features, UMAP_PARAMS), HDBSCAN_PARAMS)
    row = {"features": name, **score(labels, truth), "merged_sign_pairs": merged_pairs(labels, answer)}
    accuracy = sign_accuracy(features, answer).assign(features=name)
    log(f"{name}: ARI {row['ARI']:.3f} / 正解率 {row['majority_accuracy']:.3f} / ノイズ {row['noise_fraction']:.2f}"
        f" / クラスタ {row['n_clusters']} / 符号違いが同じクラスタ {row['merged_sign_pairs']}/16組")
    return row, accuracy


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(a * b, 1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)


# ---------------------------------------------------------------------------
# 5. 図
# ---------------------------------------------------------------------------
def plot_examples(indices: list[int], symmetry: pd.DataFrame) -> None:
    """各モードの + と − を並べ、符号の反転が何に当たるかを添える。"""
    grid = np.linspace(-1, 1, 121)
    x, y = np.meshgrid(grid, grid)
    outside = x ** 2 + y ** 2 > 1
    fig, axes = plt.subplots(2, len(indices), figsize=(2.0 * len(indices), 4.6))
    for col, j in enumerate(indices):
        values = fringe_zernike(j, x, y)
        limit = np.max(np.abs(values[~outside]))
        flags = symmetry.set_index("z").loc[j]
        kinds = [name for name in ["左右の鏡像", "上下の鏡像", "90°回転", "180°回転"] if flags[name]]
        for row, sign in enumerate((+1, -1)):
            ax = axes[row, col]
            ax.imshow(np.ma.masked_where(outside, sign * values), origin="lower", cmap="RdBu_r",
                      vmin=-limit, vmax=limit)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"Z{j}", fontsize=12)
            else:
                ax.set_xlabel("\n".join(kinds) if kinds else "回転・鏡像では\n表せない", fontsize=9)
        axes[0, 0].set_ylabel("＋（元）", fontsize=11)
        axes[1, 0].set_ylabel("−（符号を反転）", fontsize=11)
    fig.suptitle("符号を反転したときの面内傾向（下の文字は、元の模様をどう動かすと同じになるか）", fontsize=12)
    save(fig, "15_sign_flip_examples")


def plot_accuracy(accuracy: pd.DataFrame, order: list[str], series: list[tuple[str, str, str]]) -> None:
    """series は (特徴量の名前, 列名, 凡例) の並び。"""
    fig, ax = plt.subplots(figsize=(13, 4.6))
    width = 0.8 / len(series)
    positions = np.arange(len(order))
    for i, (key, column, label) in enumerate(series):
        values = accuracy[accuracy["features"] == key].set_index("mode").loc[order, column]
        ax.bar(positions + (i - (len(series) - 1) / 2) * width, values, width, label=label)
    ax.set_xticks(positions)
    ax.set_xticklabels(order, rotation=45)
    ax.set_ylim(0.5, 1.02)  # 下端の 0.5 は当てずっぽうと同じ
    ax.set_ylabel("符号の正解率（5分割の交差検証）")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(series), fontsize=9, frameon=False)
    ax.set_title("モードごとの、+ と − の見分けやすさ（縦軸の下端 0.5 は当てずっぽうと同じ）", pad=28)
    save(fig, "16_sign_flip_accuracy")


# ---------------------------------------------------------------------------
def main() -> int:
    SIGN_DIR.mkdir(parents=True, exist_ok=True)
    step3_evaluate.CACHE_DIR = SIGN_DIR / "embeddings"
    step3_evaluate.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    config = SynthConfig()

    symmetry = symmetry_table(config.zernike_indices)
    symmetry.to_csv(RESULT_DIR / "sign_flip_symmetry.csv", index=False)
    log("符号の反転に当たる変化:\n" + symmetry.to_string(index=False))

    answer, meas_x, meas_y, points = generate(config)
    order = list(dict.fromkeys(answer["mode"]))
    norm = json.loads((RESULT_DIR / "normalization_params.json").read_text(encoding="utf-8"))  # 本検証と同じ正規化
    op = build_operator(points, config.image_size, config.wafer_radius_mm, "linear")
    device = select_device()
    model = load_dinov2("cpu").to(device).eval()

    rows, accuracies = [], []
    for sigma in SMOOTH_SIGMAS_PX:
        features = extract(f"sigma{sigma}", model, device, op, meas_x, meas_y, norm, config, sigma)
        for kind in ("cls", "patch_mean"):
            row, accuracy = evaluate(f"σ{sigma} {kind}", features[kind], answer)
            rows.append(row)
            accuracies.append(accuracy)

    # 90°回した画像の特徴量をつなげると、左右の鏡像に鈍い弱点を補えるか
    base = extract(f"sigma{MAIN_SIGMA_PX}", model, device, op, meas_x, meas_y, norm, config, MAIN_SIGMA_PX)
    rotated = extract(f"sigma{MAIN_SIGMA_PX}_rot90", model, device, op, meas_x, meas_y, norm, config,
                      MAIN_SIGMA_PX, rotate=True)
    for name, features in {f"σ{MAIN_SIGMA_PX} patch_mean 90°回転のみ": rotated["patch_mean"],
                           f"σ{MAIN_SIGMA_PX} patch_mean 元＋90°回転": np.hstack([base["patch_mean"],
                                                                               rotated["patch_mean"]])}.items():
        row, accuracy = evaluate(name, features, answer)
        rows.append(row)
        accuracies.append(accuracy)

    # 比較: Zernike 係数の当てはめ（Z1～Z16 を X・Y それぞれ）
    u, v = points[:, 0] / config.wafer_radius_mm, points[:, 1] / config.wafer_radius_mm
    pseudo_inverse = np.linalg.pinv(np.stack([fringe_zernike(j, u, v) for j in ZERNIKE_FIT_TERMS], axis=1))
    fitted = np.hstack([meas_x @ pseudo_inverse.T, meas_y @ pseudo_inverse.T])
    row, accuracy = evaluate("Zernike当てはめ", fitted, answer)
    rows.append(row)
    accuracies.append(accuracy)

    # DINOv2 が左右反転・上下反転にどれだけ鈍いか（σ24 の CLS）
    mirror_lr = extract(f"sigma{MAIN_SIGMA_PX}_mirror", model, device, op, meas_x, meas_y, norm, config,
                        MAIN_SIGMA_PX, mirror=True)["cls"]
    mirror_ud = extract(f"sigma{MAIN_SIGMA_PX}_flipud", model, device, op, meas_x, meas_y, norm, config,
                        MAIN_SIGMA_PX, flip_ud=True)["cls"]
    original = base["cls"]
    cos_mirror = cosine(original, mirror_lr)
    cos_flip_ud = cosine(original, mirror_ud)
    cos_other = cosine(original, np.roll(original, 1, axis=0))  # 隣の行＝別の Wafer との近さの目安
    log(f"cos 類似度の平均: 左右反転 {cos_mirror.mean():.3f} / 上下反転 {cos_flip_ud.mean():.3f}"
        f" / 別のWafer {cos_other.mean():.3f}")

    clustering = pd.DataFrame(rows)
    clustering.to_csv(RESULT_DIR / "sign_flip_clustering.csv", index=False)
    accuracy_table = pd.concat(accuracies, ignore_index=True)
    accuracy_table.to_csv(RESULT_DIR / "sign_flip_pair_accuracy.csv", index=False)
    log("\n" + accuracy_table.pivot_table(index="mode", columns="features", values="knn_sign_acc", sort=False)
        .loc[order].round(3).to_string())

    plot_examples(config.zernike_indices, symmetry)
    main_name = f"σ{MAIN_SIGMA_PX} patch_mean"
    plot_accuracy(accuracy_table, order, [
        (main_name, "knn_sign_acc", f"近い10枚の多数決（DINOv2 σ{MAIN_SIGMA_PX}・教師なしに近い）"),
        (f"{main_name} 元＋90°回転", "knn_sign_acc", "近い10枚の多数決（90°回した画像の特徴量もつなげる）"),
        (main_name, "logistic_sign_acc", f"ロジスティック回帰（DINOv2 σ{MAIN_SIGMA_PX}・正解を使って学習）"),
    ])

    summary = json.loads((RESULT_DIR / "summary.json").read_text(encoding="utf-8"))
    summary["sign_flip"] = {
        "n_classes": int(answer["class_id"].nunique()), "wafers_per_class": WAFERS_PER_CLASS,
        "seed": SIGN_FLIP_SEED, "umap": UMAP_PARAMS, "hdbscan": HDBSCAN_PARAMS,
        "cos_mirror_lr_mean": float(cos_mirror.mean()), "cos_flip_ud_mean": float(cos_flip_ud.mean()),
        "cos_other_wafer_mean": float(cos_other.mean()),
        "clustering": clustering[["features", "ARI", "majority_accuracy", "noise_fraction", "n_clusters",
                                  "merged_sign_pairs"]].to_dict(orient="records"),
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("完了")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
