"""量産を想定した合成Wafer（多数のZernikeモードの混合＋Zernikeでは表せない異常傾向）の共通部品。

- 全Waferに、16モード（X・Y成分 × Fringe Z2～Z9）のうち10～16個をランダムな強さ・符号で混ぜる
- そのうえで、7クラス（異常なし＋6種類の異常傾向）のどれか1つを重ねる。異常傾向はZernikeでは表せない形にする
- 画像化・Zernike・計測レイアウトは validation/zernike_synthetic/common.py をそのまま使う
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SYNTH_DIR = HERE.parent / "zernike_synthetic"
sys.path.insert(0, str(SYNTH_DIR))
from common import (SynthConfig, build_operator, fit_normalization, fringe_zernike, make_layout,  # noqa: E402,F401
                    render_uint8)

WORK_DIR = HERE / "work"          # 大きな中間ファイル（Git 管理外）
RESULT_DIR = HERE / "results"     # 結果の表・図（Git 管理）
FIGURE_DIR = RESULT_DIR / "figures"

ANOMALY_TYPES = ["none", "edge_ring", "local_spot", "scratch", "sector_step", "shot_fingerprint", "swirl"]
ANOMALY_LABELS = {
    "none": "異常なし",
    "edge_ring": "外周の跳ね",
    "local_spot": "局所スポット",
    "scratch": "線状の傷",
    "sector_step": "扇形の段差",
    "shot_fingerprint": "Shot内の傾向",
    "swirl": "渦",
}


@dataclass
class MixedConfig:
    seed: int = 20261213
    n_wafers: int = 10_000
    # Zernike の混合: 各 Wafer で 16 モードから何個選ぶか（両端を含む）
    n_modes_range: tuple[int, int] = (10, 16)
    # 選んだモードの係数の大きさ [nm]。対数一様にして「強いモード・弱いモード」が Wafer ごとに入れ替わるようにする
    coef_range_nm: tuple[float, float] = (0.3, 8.0)
    offset_sd_nm: float = 1.0
    noise_sd_range_nm: tuple[float, float] = (0.5, 4.0)
    # 異常傾向の強さ（最大の変位）[nm]
    anomaly_amp_range_nm: tuple[float, float] = (3.0, 10.0)
    edge_ring_start: float = 0.75               # 外周の跳ねが始まる半径（Wafer 半径に対する比）
    spot_width_mm: tuple[float, float] = (15.0, 30.0)
    spot_center_max: float = 0.75
    scratch_half_width_mm: tuple[float, float] = (8.0, 15.0)
    scratch_offset_max: float = 0.6
    sector_width_deg: tuple[float, float] = (60.0, 120.0)
    # Shot内の傾向は全面に出るため、ほかの異常と同程度の RMS になるよう強さを半分にする
    shot_fingerprint_scale: float = 0.5
    # 比較用・残差の画像化で当てはめる Zernike の項（Z1～Z16）
    fit_terms: tuple[int, ...] = tuple(range(1, 17))
    base: SynthConfig = field(default_factory=SynthConfig)


def mode_names(config: MixedConfig) -> list[str]:
    return [f"{c}:Z{j}" for c in config.base.components for j in config.base.zernike_indices]


def polar(points: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    rho = np.hypot(points[:, 0], points[:, 1]) / radius
    theta = np.arctan2(points[:, 1], points[:, 0])
    return rho, theta


def anomaly_field(kind: str, amp: float, layout: pd.DataFrame, config: MixedConfig,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict]:
    """異常傾向 1 つ分の (dX, dY) [nm] と、その形のパラメータを返す。"""
    points = layout[["Mark_PosX", "Mark_PosY"]].to_numpy()
    radius = config.base.wafer_radius_mm
    rho, theta = polar(points, radius)
    n = len(points)
    params: dict = {}
    if kind == "none":
        return np.zeros(n), np.zeros(n), params
    if kind == "edge_ring":  # 外周だけ半径方向に跳ねる（Z9 までの多項式では表せない急な立ち上がり）
        start = config.edge_ring_start
        profile = np.clip((rho - start) / (1 - start), 0, None) ** 2
        sign = rng.choice([-1, 1])
        params = {"sign": int(sign)}
        return sign * amp * profile * np.cos(theta), sign * amp * profile * np.sin(theta), params
    if kind == "local_spot":  # 1 か所だけ、決まった向きにずれる
        r0 = config.spot_center_max * np.sqrt(rng.uniform())
        t0 = rng.uniform(0, 2 * np.pi)
        center = radius * r0 * np.array([np.cos(t0), np.sin(t0)])
        width = rng.uniform(*config.spot_width_mm)
        direction = rng.uniform(0, 2 * np.pi)
        profile = np.exp(-np.sum((points - center) ** 2, axis=1) / (2 * width ** 2))
        params = {"center_x_mm": float(center[0]), "center_y_mm": float(center[1]), "width_mm": float(width)}
        return amp * profile * np.cos(direction), amp * profile * np.sin(direction), params
    if kind == "scratch":  # 直線に沿った細い帯が、帯と直角の向きにずれる
        angle = rng.uniform(0, np.pi)
        normal = np.array([-np.sin(angle), np.cos(angle)])
        offset = rng.uniform(-1, 1) * config.scratch_offset_max * radius
        half_width = rng.uniform(*config.scratch_half_width_mm)
        distance = points @ normal - offset
        profile = np.exp(-distance ** 2 / (2 * half_width ** 2))
        sign = rng.choice([-1, 1])
        params = {"angle_deg": float(np.degrees(angle)), "offset_mm": float(offset), "half_width_mm": float(half_width)}
        return sign * amp * profile * normal[0], sign * amp * profile * normal[1], params
    if kind == "sector_step":  # 扇形の範囲だけ一様にずれる（境目で段差になる）
        start = rng.uniform(-np.pi, np.pi)
        width = np.radians(rng.uniform(*config.sector_width_deg))
        inside = np.mod(theta - start, 2 * np.pi) < width
        direction = rng.uniform(0, 2 * np.pi)
        params = {"start_deg": float(np.degrees(start)), "width_deg": float(np.degrees(width))}
        return amp * inside * np.cos(direction), amp * inside * np.sin(direction), params
    if kind == "shot_fingerprint":  # すべての Shot で同じ、Shot 内の倍率・回転
        target = layout[["Target_PosX", "Target_PosY"]].to_numpy()
        scale = np.max(np.hypot(target[:, 0], target[:, 1])) / config.shot_fingerprint_scale
        mix = rng.uniform(0, 2 * np.pi)  # 倍率と回転の混ぜ具合
        magnification, rotation = np.cos(mix), np.sin(mix)
        dx = amp * (magnification * target[:, 0] - rotation * target[:, 1]) / scale
        dy = amp * (rotation * target[:, 0] + magnification * target[:, 1]) / scale
        params = {"magnification": float(magnification), "rotation": float(rotation)}
        return dx, dy, params
    if kind == "swirl":  # 中ほどが一番強い渦（回転の強さが半径で変わる）
        sign = rng.choice([-1, 1])
        profile = np.sin(np.pi * np.clip(rho, 0, 1))
        params = {"sign": int(sign)}
        return -sign * amp * profile * np.sin(theta), sign * amp * profile * np.cos(theta), params
    raise ValueError(f"未対応の異常傾向: {kind}")


def generate(config: MixedConfig) -> dict:
    """合成 Wafer を作る。測定値・正解表・各成分（Zernike だけ／異常だけ）を返す。"""
    rng = np.random.default_rng(config.seed)
    layout = make_layout(config.base)
    points = layout[["Mark_PosX", "Mark_PosY"]].to_numpy()
    u, v = points[:, 0] / config.base.wafer_radius_mm, points[:, 1] / config.base.wafer_radius_mm
    basis = np.stack([fringe_zernike(j, u, v) for j in config.base.zernike_indices], axis=1)  # (n_points, 8)
    names = mode_names(config)
    n_modes, n_j, n_points = len(names), len(config.base.zernike_indices), len(points)

    anomaly_ids = np.arange(config.n_wafers) % len(ANOMALY_TYPES)
    rng.shuffle(anomaly_ids)
    coefficients = np.zeros((config.n_wafers, n_modes))
    n_mixed = rng.integers(config.n_modes_range[0], config.n_modes_range[1] + 1, size=config.n_wafers)
    low, high = np.log(config.coef_range_nm[0]), np.log(config.coef_range_nm[1])
    anomaly_x = np.zeros((config.n_wafers, n_points))
    anomaly_y = np.zeros((config.n_wafers, n_points))
    anomaly_amp = np.zeros(config.n_wafers)
    anomaly_params = []
    for wafer in range(config.n_wafers):
        chosen = rng.choice(n_modes, size=n_mixed[wafer], replace=False)
        coefficients[wafer, chosen] = rng.choice([-1, 1], size=len(chosen)) * np.exp(rng.uniform(low, high, len(chosen)))
        kind = ANOMALY_TYPES[anomaly_ids[wafer]]
        amp = rng.uniform(*config.anomaly_amp_range_nm) if kind != "none" else 0.0
        anomaly_x[wafer], anomaly_y[wafer], params = anomaly_field(kind, amp, layout, config, rng)
        anomaly_amp[wafer] = amp
        anomaly_params.append(params)
    offsets = rng.normal(0, config.offset_sd_nm, size=(config.n_wafers, 2))
    noise_sd = rng.uniform(*config.noise_sd_range_nm, size=config.n_wafers)

    zernike_x = coefficients[:, :n_j] @ basis.T + offsets[:, [0]]
    zernike_y = coefficients[:, n_j:] @ basis.T + offsets[:, [1]]
    meas_x = zernike_x + anomaly_x + rng.normal(size=zernike_x.shape) * noise_sd[:, None]
    meas_y = zernike_y + anomaly_y + rng.normal(size=zernike_y.shape) * noise_sd[:, None]

    zernike_rms = np.sqrt(np.mean((zernike_x - offsets[:, [0]]) ** 2 + (zernike_y - offsets[:, [1]]) ** 2, axis=1))
    anomaly_rms = np.sqrt(np.mean(anomaly_x ** 2 + anomaly_y ** 2, axis=1))
    abs_coef = np.abs(coefficients)
    dominant = abs_coef.argmax(axis=1)
    answer = pd.DataFrame({
        "wafer_uid": [f"M{i:05d}" for i in range(config.n_wafers)],
        "anomaly_id": anomaly_ids,
        "anomaly_type": [ANOMALY_TYPES[a] for a in anomaly_ids],
        "anomaly_label": [ANOMALY_LABELS[ANOMALY_TYPES[a]] for a in anomaly_ids],
        "anomaly_amp_nm": anomaly_amp,
        "anomaly_rms_nm": anomaly_rms,
        "zernike_rms_nm": zernike_rms,
        "anomaly_to_zernike": anomaly_rms / zernike_rms,
        "n_modes_mixed": n_mixed,
        "dominant_mode": [f"{'+' if coefficients[i, d] > 0 else '−'}{names[d]}" for i, d in enumerate(dominant)],
        "dominant_share": abs_coef.max(axis=1) / abs_coef.sum(axis=1),
        "noise_sd_nm": noise_sd,
        "offset_x_nm": offsets[:, 0],
        "offset_y_nm": offsets[:, 1],
        "anomaly_params": [json.dumps(p, ensure_ascii=False) for p in anomaly_params],
    })
    for m, name in enumerate(names):
        answer[f"coef_{name}"] = coefficients[:, m]
    return {"answer": answer, "layout": layout, "points": points,
            "meas_x": meas_x.astype(np.float32), "meas_y": meas_y.astype(np.float32),
            "anomaly_x": anomaly_x.astype(np.float32), "anomaly_y": anomaly_y.astype(np.float32)}


def fit_matrix(points: np.ndarray, config: MixedConfig) -> tuple[np.ndarray, np.ndarray]:
    """Zernike の基底 (n_points, n_terms) と、測定値 → 係数の最小二乗の行列（擬似逆行列）を返す。"""
    u, v = points[:, 0] / config.base.wafer_radius_mm, points[:, 1] / config.base.wafer_radius_mm
    basis = np.stack([fringe_zernike(j, u, v) for j in config.fit_terms], axis=1)
    return basis, np.linalg.pinv(basis)


def zernike_residual(meas: np.ndarray, points: np.ndarray, config: MixedConfig) -> np.ndarray:
    """Wafer ごとに Z1～Z16 を当てはめて引いた残り（Zernike で表せない成分＋ノイズ）。"""
    basis, pseudo_inverse = fit_matrix(points, config)
    return meas - (meas @ pseudo_inverse.T) @ basis.T


def save_config(config: MixedConfig, path: Path) -> None:
    path.write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8")
