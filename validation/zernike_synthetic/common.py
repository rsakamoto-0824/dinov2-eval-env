"""Zernike合成データによる検証の共通部品。

- 計測レイアウト（Shot・Markの実座標）
- Fringe Zernike 多項式（非正規化）
- 正解ラベル付きの合成Waferの生成
- Wafer Map 画像化（Notebook 第6節と同じ規則を、同じレイアウトの全Waferで使い回せる形にしたもの）

画像化の規則は notebooks/overlay_wafer_dinov2_features.ipynb の第6節と同じ:
  画素中心 x=(col+0.5)/W*2R-R, y=R-(row+0.5)/H*2R（上が +Y）、Wafer外と未計測は 0、
  有効値は [VALID_PIXEL_MIN, 1]、正規化は全有効点の 1・99 パーセンタイルで clip。
"""
from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import gaussian_filter
from scipy.spatial import Delaunay, cKDTree

HERE = Path(__file__).resolve().parent
WORK_DIR = HERE / "work"        # 大きな中間ファイル（Git 管理外）
RESULT_DIR = HERE / "results"   # 結果の表・図（Git 管理）


@dataclass
class SynthConfig:
    seed: int = 20261211
    n_wafers: int = 10_000
    wafer_radius_mm: float = 150.0
    # 計測レイアウト（Shot ピッチと Shot 内の4 Mark）
    shot_pitch_mm: tuple[float, float] = (26.0, 33.0)
    shot_center_max_radius_mm: float = 140.0
    mark_offsets_mm: tuple[tuple[float, float], ...] = ((-10, -14), (10, -14), (-10, 14), (10, 14))
    # 潜在モード = (成分, Fringe Zernike 番号)。X と Y を別々に表す（Overlay は成分ごとに分解する前提）
    zernike_indices: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9)
    components: tuple[str, ...] = ("X", "Y")
    # 正解クラス = モードの組み合わせ（符号つき）。クラス数と、組み合わせるモード数の内訳
    combo_sizes: dict[int, int] = field(default_factory=lambda: {1: 6, 2: 8, 3: 6})
    # 係数の大きさ [nm]（Wafer ごと・モードごとに一様乱数）。符号はクラスごとに固定
    amplitude_range_nm: tuple[float, float] = (3.0, 8.0)
    # Wafer ごとのホワイトノイズの標準偏差 [nm]（Wafer ごとに一様乱数で決める＝任意のノイズ）
    noise_sd_range_nm: tuple[float, float] = (0.5, 4.0)
    # 全モードに入る小さな係数（クラスに無いモードの混入）と並進オフセット [nm]
    nuisance_sd_nm: float = 0.5
    offset_sd_nm: float = 1.0
    # 画像化
    image_size: int = 224
    valid_pixel_min: float = 0.05
    percentiles: tuple[float, float] = (1.0, 99.0)


# ---------------------------------------------------------------------------
# レイアウトと Zernike
# ---------------------------------------------------------------------------
def make_layout(config: SynthConfig) -> pd.DataFrame:
    pitch_x, pitch_y = config.shot_pitch_mm
    limit = config.wafer_radius_mm + max(pitch_x, pitch_y)
    xs = np.arange(-np.floor(limit / pitch_x), np.floor(limit / pitch_x) + 1) * pitch_x
    ys = np.arange(-np.floor(limit / pitch_y), np.floor(limit / pitch_y) + 1) * pitch_y
    rows = []
    shot_no = 0
    for field_y in ys[::-1]:
        for field_x in xs:
            if np.hypot(field_x, field_y) >= config.shot_center_max_radius_mm:
                continue
            shot_no += 1
            for mark_no, (dx, dy) in enumerate(config.mark_offsets_mm, start=1):
                x, y = field_x + dx, field_y + dy
                if np.hypot(x, y) >= config.wafer_radius_mm:  # Notebook と同じく r>=R は除外
                    continue
                rows.append({"ShotNo": shot_no, "MarkNo": mark_no, "Field_PosX": field_x, "Field_PosY": field_y,
                             "Target_PosX": float(dx), "Target_PosY": float(dy), "Mark_PosX": x, "Mark_PosY": y})
    return pd.DataFrame(rows)


def fringe_zernike(index: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fringe Zernike（非正規化）。x, y は半径で割った値（単位円）。"""
    r2 = x * x + y * y
    table = {
        1: lambda: np.ones_like(x),
        2: lambda: x,
        3: lambda: y,
        4: lambda: 2 * r2 - 1,
        5: lambda: x * x - y * y,
        6: lambda: 2 * x * y,
        7: lambda: (3 * r2 - 2) * x,
        8: lambda: (3 * r2 - 2) * y,
        9: lambda: 6 * r2 * r2 - 6 * r2 + 1,
        10: lambda: x ** 3 - 3 * x * y * y,
        11: lambda: 3 * x * x * y - y ** 3,
        12: lambda: (4 * r2 - 3) * (x * x - y * y),
        13: lambda: (4 * r2 - 3) * 2 * x * y,
        14: lambda: (10 * r2 * r2 - 12 * r2 + 3) * x,
        15: lambda: (10 * r2 * r2 - 12 * r2 + 3) * y,
        16: lambda: 20 * r2 ** 3 - 30 * r2 * r2 + 12 * r2 - 1,
    }
    if index not in table:
        raise ValueError(f"Fringe Zernike Z{index} は未対応です（1～16）")
    return table[index]()


def mode_names(config: SynthConfig) -> list[str]:
    return [f"{c}:Z{j}" for c in config.components for j in config.zernike_indices]


def zernike_basis(layout: pd.DataFrame, indices: list[int], radius: float) -> np.ndarray:
    x = layout["Mark_PosX"].to_numpy() / radius
    y = layout["Mark_PosY"].to_numpy() / radius
    return np.stack([fringe_zernike(j, x, y) for j in indices], axis=1)  # (n_points, n_modes)


# ---------------------------------------------------------------------------
# 正解クラスと合成 Wafer
# ---------------------------------------------------------------------------
def design_classes(config: SynthConfig, rng: np.random.Generator) -> list[dict]:
    """モードの組み合わせ（符号つき）を重複なく選ぶ。全モードが少なくとも1回出るまで選び直す。"""
    names = mode_names(config)
    for _ in range(1000):
        classes, used = [], set()
        for size, count in sorted(config.combo_sizes.items()):
            candidates = list(itertools.combinations(range(len(names)), size))
            picked = rng.choice(len(candidates), size=count, replace=False)
            for index in picked:
                combo = candidates[index]
                signs = rng.choice([-1, 1], size=size)
                classes.append({"modes": [names[m] for m in combo], "mode_index": list(combo),
                                "signs": signs.tolist()})
                used.update(combo)
        if len(used) == len(names):
            for class_id, item in enumerate(classes):
                item["class_id"] = class_id
                item["label"] = " ".join(f"{'+' if s > 0 else '−'}{m}" for m, s in zip(item["modes"], item["signs"]))
            return classes
    raise RuntimeError("全モードを含むクラスの組み合わせを作れませんでした。combo_sizes を見直してください")


def generate_wafers(config: SynthConfig) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[dict], pd.DataFrame]:
    """合成 Wafer を作る。

    戻り値: answer_key（1行=1Wafer の正解表）、measX・measY（(n_wafers, n_points) [nm]）、クラス定義、レイアウト
    """
    rng = np.random.default_rng(config.seed)
    layout = make_layout(config)
    names = mode_names(config)
    n_modes, n_points = len(names), len(layout)
    basis = zernike_basis(layout, list(config.zernike_indices), config.wafer_radius_mm)  # (n_points, n_j)
    piston = np.ones(n_points)
    classes = design_classes(config, rng)

    class_ids = np.arange(config.n_wafers) % len(classes)
    rng.shuffle(class_ids)
    coefficients = rng.normal(0, config.nuisance_sd_nm, size=(config.n_wafers, n_modes))  # 混入（全モード）
    main_coefficients = np.zeros((config.n_wafers, n_modes))
    for wafer, class_id in enumerate(class_ids):
        definition = classes[class_id]
        magnitudes = rng.uniform(*config.amplitude_range_nm, size=len(definition["mode_index"]))
        main_coefficients[wafer, definition["mode_index"]] = magnitudes * np.array(definition["signs"])
    coefficients += main_coefficients
    offsets = rng.normal(0, config.offset_sd_nm, size=(config.n_wafers, 2))
    noise_sd = rng.uniform(*config.noise_sd_range_nm, size=config.n_wafers)

    n_j = len(config.zernike_indices)
    signal_x = coefficients[:, :n_j] @ basis.T + offsets[:, [0]] * piston
    signal_y = coefficients[:, n_j:] @ basis.T + offsets[:, [1]] * piston
    meas_x = signal_x + rng.normal(size=signal_x.shape) * noise_sd[:, None]
    meas_y = signal_y + rng.normal(size=signal_y.shape) * noise_sd[:, None]
    class_signal = np.hstack([main_coefficients[:, :n_j] @ basis.T, main_coefficients[:, n_j:] @ basis.T])
    signal_rms = np.sqrt((class_signal ** 2).mean(axis=1))

    answer_key = pd.DataFrame({
        "wafer_uid": [f"S{i:05d}" for i in range(config.n_wafers)],
        "class_id": class_ids,
        "class_label": [classes[c]["label"] for c in class_ids],
        "n_modes_in_class": [len(classes[c]["modes"]) for c in class_ids],
        "noise_sd_nm": noise_sd,
        "class_signal_rms_nm": signal_rms,
        "snr": signal_rms / noise_sd,
        "offset_x_nm": offsets[:, 0],
        "offset_y_nm": offsets[:, 1],
    })
    for m, name in enumerate(names):
        answer_key[f"present_{name}"] = main_coefficients[:, m] != 0
        answer_key[f"coef_{name}"] = coefficients[:, m]
    return answer_key, meas_x.astype(np.float32), meas_y.astype(np.float32), classes, layout


def save_config(config: SynthConfig, path: Path) -> None:
    path.write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2, default=list), encoding="utf-8")


# ---------------------------------------------------------------------------
# 画像化（同じレイアウトの全 Wafer で補間の重みを使い回す）
# ---------------------------------------------------------------------------
@dataclass
class ImagingOperator:
    """値ベクトル (n_points,) → 画像 (H*W,) の線形写像。範囲外は covered=False。"""
    method: str
    matrix: sparse.csr_matrix   # (H*W, n_points)
    covered: np.ndarray         # (H*W,) bool
    image_size: int


def pixel_centers(size: int, radius: float) -> tuple[np.ndarray, np.ndarray]:
    centers = (np.arange(size) + 0.5) / size * 2 * radius - radius
    grid_x = np.tile(centers, (size, 1))
    grid_y = np.tile(centers[::-1][:, None], (1, size))
    return grid_x, grid_y


def build_operator(points: np.ndarray, size: int, radius: float, method: str) -> ImagingOperator:
    grid_x, grid_y = pixel_centers(size, radius)
    targets = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    inside = np.hypot(targets[:, 0], targets[:, 1]) < radius
    n_pixels, n_points = len(targets), len(points)

    # 測定点が入る画素（補間なしの画像。同じ画素に複数点あれば平均）
    scale = size / (2 * radius)
    cols = np.clip(np.floor((points[:, 0] + radius) * scale).astype(int), 0, size - 1)
    rows = np.clip(np.floor((radius - points[:, 1]) * scale).astype(int), 0, size - 1)
    pixel_of_point = rows * size + cols
    counts = np.bincount(pixel_of_point, minlength=n_pixels)
    raster = sparse.csr_matrix((1.0 / counts[pixel_of_point], (pixel_of_point, np.arange(n_points))),
                               shape=(n_pixels, n_points))
    raster_covered = (counts > 0) & inside
    if method == "none":
        return ImagingOperator(method, raster.multiply(raster_covered[:, None]).tocsr(), raster_covered, size)

    triangulation = Delaunay(points)
    simplex = triangulation.find_simplex(targets)
    region = inside & (simplex >= 0)  # 凸包の中だけ（外挿しない）
    region_index = np.flatnonzero(region)
    if method == "linear":
        transform = triangulation.transform[simplex[region_index]]
        delta = targets[region_index] - transform[:, 2]
        bary = np.einsum("ijk,ik->ij", transform[:, :2], delta)
        weights = np.column_stack([bary, 1 - bary.sum(axis=1)])
        vertices = triangulation.simplices[simplex[region_index]]
        interp = sparse.csr_matrix((weights.ravel(), (np.repeat(region_index, 3), vertices.ravel())),
                                   shape=(n_pixels, n_points))
    elif method == "nearest":
        _, nearest = cKDTree(points).query(targets[region_index])
        interp = sparse.csr_matrix((np.ones(len(region_index)), (region_index, nearest)), shape=(n_pixels, n_points))
    else:
        raise ValueError(f"未対応の method: {method}")
    # 凸包の外でも測定点そのものの画素は実測値を残す（Notebook と同じ）
    keep_raster = raster_covered & ~region
    matrix = (interp + raster.multiply(keep_raster[:, None])).tocsr()
    return ImagingOperator(method, matrix, region | keep_raster, size)


def fit_normalization(meas_x: np.ndarray, meas_y: np.ndarray, percentiles: tuple[float, float]) -> dict:
    magnitude = np.sqrt(meas_x.astype(np.float64) ** 2 + meas_y.astype(np.float64) ** 2)
    params = {}
    for name, values in (("measX", meas_x), ("measY", meas_y), ("magnitude", magnitude)):
        low, high = np.percentile(values, percentiles)
        params[name] = {"low": float(low), "high": float(high)}
    return params


def smooth_in_region(image: np.ndarray, covered: np.ndarray, size: int, sigma_px: float) -> np.ndarray:
    """値のある画素だけで重み付き平均するガウス平滑化（範囲外の 0 を混ぜない）。"""
    values = np.where(covered, image, 0.0).reshape(size, size)
    weights = covered.reshape(size, size).astype(np.float64)
    numerator = gaussian_filter(values, sigma_px, mode="constant")
    denominator = gaussian_filter(weights, sigma_px, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        smoothed = numerator / denominator
    return np.where(covered, smoothed.ravel(), 0.0)


def render_uint8(op: ImagingOperator, meas_x: np.ndarray, meas_y: np.ndarray, norm: dict,
                 valid_min: float, smooth_sigma_px: float = 0.0) -> np.ndarray:
    """1 Wafer 分の点の値 → (H, W, 3) uint8。チャネルは measX, measY, magnitude。

    smooth_sigma_px > 0 のときは、補間後の画像を値のある範囲の中だけでガウス平滑化する（ノイズの模様を抑える）。
    """
    channels = []
    magnitude = np.sqrt(meas_x.astype(np.float64) ** 2 + meas_y.astype(np.float64) ** 2)
    for name, values in (("measX", meas_x), ("measY", meas_y), ("magnitude", magnitude)):
        image = op.matrix @ values.astype(np.float64)
        if smooth_sigma_px > 0:
            image = smooth_in_region(image, op.covered, op.image_size, smooth_sigma_px)
        low, high = norm[name]["low"], norm[name]["high"]
        scaled = np.clip((image - low) / (high - low), 0, 1)
        channels.append(np.where(op.covered, valid_min + (1 - valid_min) * scaled, 0.0))
    stacked = np.stack(channels, axis=-1).reshape(op.image_size, op.image_size, 3)
    return np.round(stacked * 255).astype(np.uint8)
