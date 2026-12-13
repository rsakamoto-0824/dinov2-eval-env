"""ショット4点計測を想定した合成Wafer と、3通りの画像化（まとめる／マークごと／Shot成分に分解）の共通部品。

想定する目的は2つ:
  1. 重ね合わせの面内傾向をグループ分けする（装置・条件ごとに似た傾向が出る前提）
  2. 異常な傾向を検知する（正常なWaferから外れたものを拾う）

合成Waferの作り方（1点＝Shot s の Mark m）:
  ずれ = Wafer成分（Zernike 10～16モードの混合） + Shot成分（Shot内の倍率・回転などの1次の項） + ホワイトノイズ
  正常なWaferは 8 グループ = Wafer成分の基本形 4種 × Shot成分の基本形 2種。
  同じWafer成分でShot成分だけが違うグループの組があるので、Shot成分を見分けられるかが分かる。
  異常は、Zernikeでは表せないWafer面の傾向 5種と、Shot内（マーク間）にしか現れない傾向 3種。

画像化（DINOv2 に入れる画像の作り方）:
  A まとめる      : 全マークの点を1枚の Wafer Map にする（従来の Notebook と同じ）
  B マークごと    : マーク番号ごとに1枚ずつ、計4枚の Wafer Map にする（チャネルを分ける）
  C Shot成分に分解: Shot ごとに4点へ1次の式を当てはめ、Shot中心のずれ（1枚）と Shot内の倍率・回転（1枚）にする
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
MIXED_DIR = HERE.parent / "zernike_mixed"
sys.path.insert(0, str(SYNTH_DIR))
sys.path.insert(0, str(MIXED_DIR))
from common import SynthConfig, build_operator, fringe_zernike, make_layout, smooth_in_region  # noqa: E402,F401
from mixed_common import MixedConfig, anomaly_field  # noqa: E402

WORK_DIR = HERE / "work"          # 大きな中間ファイル（Git 管理外）
RESULT_DIR = HERE / "results"     # 結果の表・図（Git 管理）
FIGURE_DIR = RESULT_DIR / "figures"

WAFER_ANOMALIES = ["edge_ring", "local_spot", "scratch", "sector_step", "swirl"]
SHOT_ANOMALIES = ["local_shot_intrafield", "single_mark_offset", "intrafield_global"]
ANOMALY_TYPES = ["none"] + WAFER_ANOMALIES + SHOT_ANOMALIES
ANOMALY_LABELS = {
    "none": "異常なし",
    "edge_ring": "外周の跳ね",
    "local_spot": "局所スポット",
    "scratch": "線状の傷",
    "sector_step": "扇形の段差",
    "swirl": "渦",
    "local_shot_intrafield": "一部のShotだけShot内が崩れる",
    "single_mark_offset": "特定マークだけずれる",
    "intrafield_global": "全ShotのShot内が大きい",
}
VIEW_LABELS = {"A": "A まとめる（1枚）", "B": "B マークごと（4枚）", "C": "C Shot成分に分解（2枚）"}


@dataclass
class Shot4Config:
    seed: int = 20261214
    n_groups_wafer: int = 4               # Wafer成分の基本形の数
    n_groups_shot: int = 2                # Shot成分の基本形の数
    n_normal_per_group: int = 500
    n_anomaly_per_type: int = 150
    # Wafer成分の基本形: 16モードから選ぶ数と係数 [nm]
    base_n_modes: int = 12
    base_coef_range_nm: tuple[float, float] = (2.0, 8.0)
    # Wafer ごとのばらつき: 基本形の倍率と、上乗せするランダムな混合（10～16モード）
    base_scale_range: tuple[float, float] = (0.7, 1.3)
    var_n_modes_range: tuple[int, int] = (10, 16)
    var_coef_range_nm: tuple[float, float] = (0.3, 3.0)
    offset_sd_nm: float = 1.0
    noise_sd_range_nm: tuple[float, float] = (0.5, 3.0)
    # Shot成分 [nm/mm（＝ppm）]: Wafer ごとの揺らぎと、Shot ごとの揺らぎ
    shot_scale_range: tuple[float, float] = (0.7, 1.3)
    shot_wafer_sd_ppm: float = 0.05
    shot_each_sd_ppm: float = 0.03
    # 異常の強さ [nm]（Wafer面の傾向は最大の変位、Shot内の傾向は Shot の角のマークでの変位）
    wafer_anomaly_amp_nm: tuple[float, float] = (3.0, 10.0)
    local_shot_amp_nm: tuple[float, float] = (3.0, 10.0)
    local_shot_radius_mm: tuple[float, float] = (30.0, 50.0)
    single_mark_amp_nm: tuple[float, float] = (2.0, 6.0)
    intrafield_global_amp_nm: tuple[float, float] = (2.0, 6.0)
    # 比較用の Zernike 当てはめ（Wafer面は Z1～Z16、Shot内の項の面内分布は Z1～Z9）
    fit_terms: tuple[int, ...] = tuple(range(1, 17))
    intrafield_fit_terms: tuple[int, ...] = tuple(range(1, 10))
    base: SynthConfig = field(default_factory=SynthConfig)
    mixed: MixedConfig = field(default_factory=MixedConfig)


def mode_names(config: Shot4Config) -> list[str]:
    return [f"{c}:Z{j}" for c in config.base.components for j in config.base.zernike_indices]


def shot_base_params(kind: int, field_xy: np.ndarray, radius: float) -> np.ndarray:
    """Shot成分の基本形。Shot ごとの 1次の項 (a, b, c, d) [ppm] を返す。

    dx = a*tx + b*ty, dy = c*tx + d*ty（tx, ty は Shot 中心からのマーク位置 [mm]）。
    倍率 = (a+d)/2、回転 = (c-b)/2。
    """
    u, v = field_xy[:, 0] / radius, field_xy[:, 1] / radius
    r2 = u * u + v * v
    params = np.zeros((len(field_xy), 4))
    if kind == 0:  # 倍率が主で、外周ほど大きくなる（熱による伸びを想定）
        magnification = 0.10 + 0.20 * r2
        params[:, 0] = magnification
        params[:, 3] = magnification
    elif kind == 1:  # 回転が主で、X 方向に傾きがある（ステージのヨーを想定）＋一定の直交度
        rotation = 0.20 * u + 0.05
        params[:, 1] = -rotation + 0.06
        params[:, 2] = rotation + 0.06
    else:
        raise ValueError(f"未対応の Shot成分の基本形: {kind}")
    return params


def intrafield_displacement(params_per_shot: np.ndarray, shot_index: np.ndarray, target: np.ndarray) -> tuple:
    p = params_per_shot[shot_index]
    dx = p[:, 0] * target[:, 0] + p[:, 1] * target[:, 1]
    dy = p[:, 2] * target[:, 0] + p[:, 3] * target[:, 1]
    return dx, dy


def random_mixture(rng: np.random.Generator, n_modes: int, n_pick: int, coef_range: tuple[float, float]) -> np.ndarray:
    coefficients = np.zeros(n_modes)
    chosen = rng.choice(n_modes, size=n_pick, replace=False)
    low, high = np.log(coef_range[0]), np.log(coef_range[1])
    coefficients[chosen] = rng.choice([-1, 1], size=n_pick) * np.exp(rng.uniform(low, high, n_pick))
    return coefficients


def shot_anomaly(kind: str, amp: float, layout: pd.DataFrame, shots: pd.DataFrame, shot_index: np.ndarray,
                 config: Shot4Config, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict]:
    """Shot内（マーク間）にしか現れない異常。"""
    target = layout[["Target_PosX", "Target_PosY"]].to_numpy()
    corner = np.max(np.hypot(target[:, 0], target[:, 1]))  # 角のマークまでの距離 [mm]
    n = len(layout)
    if kind == "local_shot_intrafield":  # ある範囲の Shot だけ、Shot内の倍率・回転が跳ねる（Shot中心はずれない）
        r0 = 0.7 * config.base.wafer_radius_mm * np.sqrt(rng.uniform())
        t0 = rng.uniform(0, 2 * np.pi)
        center = r0 * np.array([np.cos(t0), np.sin(t0)])
        reach = rng.uniform(*config.local_shot_radius_mm)
        field_xy = shots[["Field_PosX", "Field_PosY"]].to_numpy()
        weight = np.exp(-np.sum((field_xy - center) ** 2, axis=1) / (2 * reach ** 2))
        mix = rng.uniform(0, 2 * np.pi)
        params = np.zeros((len(shots), 4))
        params[:, 0] = params[:, 3] = np.cos(mix) * weight * amp / corner
        params[:, 2] = np.sin(mix) * weight * amp / corner
        params[:, 1] = -params[:, 2]
        dx, dy = intrafield_displacement(params, shot_index, target)
        return dx, dy, {"center_x_mm": float(center[0]), "center_y_mm": float(center[1]), "reach_mm": float(reach)}
    if kind == "single_mark_offset":  # 1つのマーク番号だけ、全 Shot で同じ向きにずれる（マークの劣化を想定）
        mark = int(rng.integers(1, 5))
        direction = rng.uniform(0, 2 * np.pi)
        on = (layout["MarkNo"].to_numpy() == mark).astype(float)
        return amp * on * np.cos(direction), amp * on * np.sin(direction), {"mark": mark}
    if kind == "intrafield_global":  # 全 Shot で、Shot内の倍率・回転が正常の範囲を超える
        mix = rng.uniform(0, 2 * np.pi)
        params = np.zeros((len(shots), 4))
        params[:, 0] = params[:, 3] = np.cos(mix) * amp / corner
        params[:, 2] = np.sin(mix) * amp / corner
        params[:, 1] = -params[:, 2]
        dx, dy = intrafield_displacement(params, shot_index, target)
        return dx, dy, {"mix_deg": float(np.degrees(mix))}
    raise ValueError(f"未対応の異常: {kind}")


def shot_table(layout: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    shots = layout.groupby("ShotNo", sort=True)[["Field_PosX", "Field_PosY"]].first().reset_index()
    shot_index = np.searchsorted(shots["ShotNo"].to_numpy(), layout["ShotNo"].to_numpy())
    return shots, shot_index


def generate(config: Shot4Config) -> dict:
    rng = np.random.default_rng(config.seed)
    layout = make_layout(config.base)
    shots, shot_index = shot_table(layout)
    points = layout[["Mark_PosX", "Mark_PosY"]].to_numpy()
    target = layout[["Target_PosX", "Target_PosY"]].to_numpy()
    field_xy = shots[["Field_PosX", "Field_PosY"]].to_numpy()
    radius = config.base.wafer_radius_mm
    u, v = points[:, 0] / radius, points[:, 1] / radius
    basis = np.stack([fringe_zernike(j, u, v) for j in config.base.zernike_indices], axis=1)
    names = mode_names(config)
    n_modes, n_j, n_points = len(names), len(config.base.zernike_indices), len(points)

    wafer_bases = [random_mixture(rng, n_modes, config.base_n_modes, config.base_coef_range_nm)
                   for _ in range(config.n_groups_wafer)]
    shot_bases = [shot_base_params(k, field_xy, radius) for k in range(config.n_groups_shot)]
    n_groups = config.n_groups_wafer * config.n_groups_shot
    n_normal = n_groups * config.n_normal_per_group
    anomaly_kinds = ANOMALY_TYPES[1:]
    n_total = n_normal + len(anomaly_kinds) * config.n_anomaly_per_type

    group = np.concatenate([np.repeat(np.arange(n_groups), config.n_normal_per_group),
                            rng.integers(0, n_groups, size=n_total - n_normal)])
    anomaly = np.concatenate([np.zeros(n_normal, dtype=int),
                              np.repeat(np.arange(1, len(ANOMALY_TYPES)), config.n_anomaly_per_type)])
    order = rng.permutation(n_total)
    group, anomaly = group[order], anomaly[order]

    coefficients = np.zeros((n_total, n_modes))
    meas_x = np.zeros((n_total, n_points))
    meas_y = np.zeros((n_total, n_points))
    anomaly_x = np.zeros((n_total, n_points))
    anomaly_y = np.zeros((n_total, n_points))
    shot_x = np.zeros((n_total, n_points))
    shot_y = np.zeros((n_total, n_points))
    amps = np.zeros(n_total)
    params_text = []
    noise_sd = rng.uniform(*config.noise_sd_range_nm, size=n_total)
    offsets = rng.normal(0, config.offset_sd_nm, size=(n_total, 2))
    for wafer in range(n_total):
        wafer_kind, shot_kind = divmod(int(group[wafer]), config.n_groups_shot)
        n_var = rng.integers(config.var_n_modes_range[0], config.var_n_modes_range[1] + 1)
        coef = (rng.uniform(*config.base_scale_range) * wafer_bases[wafer_kind]
                + random_mixture(rng, n_modes, n_var, config.var_coef_range_nm))
        coefficients[wafer] = coef
        intra = (rng.uniform(*config.shot_scale_range) * shot_bases[shot_kind]
                 + rng.normal(0, config.shot_wafer_sd_ppm, size=4)
                 + rng.normal(0, config.shot_each_sd_ppm, size=(len(shots), 4)))
        shot_x[wafer], shot_y[wafer] = intrafield_displacement(intra, shot_index, target)

        kind = ANOMALY_TYPES[anomaly[wafer]]
        info: dict = {}
        if kind in WAFER_ANOMALIES:
            amps[wafer] = rng.uniform(*config.wafer_anomaly_amp_nm)
            anomaly_x[wafer], anomaly_y[wafer], info = anomaly_field(kind, amps[wafer], layout, config.mixed, rng)
        elif kind in SHOT_ANOMALIES:
            amp_range = {"local_shot_intrafield": config.local_shot_amp_nm,
                         "single_mark_offset": config.single_mark_amp_nm,
                         "intrafield_global": config.intrafield_global_amp_nm}[kind]
            amps[wafer] = rng.uniform(*amp_range)
            anomaly_x[wafer], anomaly_y[wafer], info = shot_anomaly(kind, amps[wafer], layout, shots, shot_index,
                                                                    config, rng)
        params_text.append(json.dumps(info, ensure_ascii=False))

    wafer_x = coefficients[:, :n_j] @ basis.T + offsets[:, [0]]
    wafer_y = coefficients[:, n_j:] @ basis.T + offsets[:, [1]]
    meas_x = wafer_x + shot_x + anomaly_x + rng.normal(size=wafer_x.shape) * noise_sd[:, None]
    meas_y = wafer_y + shot_y + anomaly_y + rng.normal(size=wafer_y.shape) * noise_sd[:, None]

    def rms(x, y):
        return np.sqrt(np.mean(x ** 2 + y ** 2, axis=1))

    answer = pd.DataFrame({
        "wafer_uid": [f"Q{i:05d}" for i in range(n_total)],
        "group": group,
        "wafer_kind": group // config.n_groups_shot,
        "shot_kind": group % config.n_groups_shot,
        "anomaly_id": anomaly,
        "anomaly_type": [ANOMALY_TYPES[a] for a in anomaly],
        "anomaly_label": [ANOMALY_LABELS[ANOMALY_TYPES[a]] for a in anomaly],
        "anomaly_amp_nm": amps,
        "anomaly_rms_nm": rms(anomaly_x, anomaly_y),
        "wafer_rms_nm": rms(wafer_x - offsets[:, [0]], wafer_y - offsets[:, [1]]),
        "shot_rms_nm": rms(shot_x, shot_y),
        "noise_sd_nm": noise_sd,
        "anomaly_params": params_text,
    })
    for m, name in enumerate(names):
        answer[f"coef_{name}"] = coefficients[:, m]
    return {"answer": answer, "layout": layout, "shots": shots, "shot_index": shot_index,
            "meas_x": meas_x.astype(np.float32), "meas_y": meas_y.astype(np.float32),
            "shot_x": shot_x.astype(np.float32), "shot_y": shot_y.astype(np.float32),
            "anomaly_x": anomaly_x.astype(np.float32), "anomaly_y": anomaly_y.astype(np.float32)}


# ---------------------------------------------------------------------------
# Shot成分への分解（C の画像化と比較用の特徴量で使う）
# ---------------------------------------------------------------------------
def decompose_shots(meas_x: np.ndarray, meas_y: np.ndarray, layout: pd.DataFrame, n_shots: int,
                    shot_index: np.ndarray) -> dict:
    """Shot ごとに dx = Tx + a*tx + b*ty, dy = Ty + c*tx + d*ty を当てはめる。

    マークが3点未満の Shot は当てはめられないので valid=False にする（外周の欠けた Shot）。
    戻り値は (n_wafers, n_shots) の配列: Tx, Ty, magnification, rotation, ortho_a, ortho_b と valid。
    """
    target = layout[["Target_PosX", "Target_PosY"]].to_numpy()
    n_wafers = len(meas_x)
    out = {key: np.zeros((n_wafers, n_shots)) for key in ("Tx", "Ty", "magnification", "rotation",
                                                          "ortho_a", "ortho_b")}
    valid = np.zeros(n_shots, dtype=bool)
    for shot in range(n_shots):
        rows = np.flatnonzero(shot_index == shot)
        if len(rows) < 3:
            continue
        valid[shot] = True
        design = np.column_stack([np.ones(len(rows)), target[rows]])
        solver = np.linalg.pinv(design)                     # (3, n_marks)
        px = meas_x[:, rows] @ solver.T                     # (n_wafers, 3) = Tx, a, b
        py = meas_y[:, rows] @ solver.T                     # Ty, c, d
        a, b, c, d = px[:, 1], px[:, 2], py[:, 1], py[:, 2]
        out["Tx"][:, shot], out["Ty"][:, shot] = px[:, 0], py[:, 0]
        out["magnification"][:, shot] = (a + d) / 2
        out["rotation"][:, shot] = (c - b) / 2
        out["ortho_a"][:, shot] = (a - d) / 2
        out["ortho_b"][:, shot] = (b + c) / 2
    out["valid"] = valid
    return out


def zernike_fit_matrix(points: np.ndarray, terms: tuple[int, ...], radius: float) -> tuple[np.ndarray, np.ndarray]:
    u, v = points[:, 0] / radius, points[:, 1] / radius
    basis = np.stack([fringe_zernike(j, u, v) for j in terms], axis=1)
    return basis, np.linalg.pinv(basis)


def save_config(config: Shot4Config, path: Path) -> None:
    path.write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# 画像化: 3チャネルの値 → 224×224×3 の uint8
# ---------------------------------------------------------------------------
def fit_channel_norm(values: dict[str, np.ndarray], percentiles: tuple[float, float]) -> dict:
    return {name: {"low": float(np.percentile(arr, percentiles[0])), "high": float(np.percentile(arr, percentiles[1]))}
            for name, arr in values.items()}


def render_channels(op, channels: list[np.ndarray], norms: list[dict], valid_min: float, sigma_px: float) -> np.ndarray:
    """点ごとの値 3 つ → 画像。Notebook と同じく、範囲外は 0、有効値は [valid_min, 1]。"""
    out = []
    for values, norm in zip(channels, norms):
        image = op.matrix @ values.astype(np.float64)
        if sigma_px > 0:
            image = smooth_in_region(image, op.covered, op.image_size, sigma_px)
        scaled = np.clip((image - norm["low"]) / (norm["high"] - norm["low"]), 0, 1)
        out.append(np.where(op.covered, valid_min + (1 - valid_min) * scaled, 0.0))
    stacked = np.stack(out, axis=-1).reshape(op.image_size, op.image_size, 3)
    return np.round(stacked * 255).astype(np.uint8)


class ViewRenderer:
    """1 Wafer 分の測定値から、画像化 A・B・C の画像（複数枚）を作る。"""

    def __init__(self, layout: pd.DataFrame, shots: pd.DataFrame, shot_index: np.ndarray, norms: dict,
                 config: Shot4Config):
        size, radius = config.base.image_size, config.base.wafer_radius_mm
        self.layout, self.shot_index, self.norms, self.config = layout, shot_index, norms, config
        self.valid_min = config.base.valid_pixel_min
        points = layout[["Mark_PosX", "Mark_PosY"]].to_numpy()
        self.op_all = build_operator(points, size, radius, "linear")
        marks = layout["MarkNo"].to_numpy()
        self.mark_rows = [np.flatnonzero(marks == m) for m in range(1, 5)]
        self.op_mark = [build_operator(points[rows], size, radius, "linear") for rows in self.mark_rows]
        self.n_shots = len(shots)
        probe = decompose_shots(np.zeros((1, len(layout))), np.zeros((1, len(layout))), layout, self.n_shots,
                                shot_index)
        self.shot_valid = probe["valid"]
        field_xy = shots[["Field_PosX", "Field_PosY"]].to_numpy()[self.shot_valid]
        self.op_shot = build_operator(field_xy, size, radius, "linear")

    def images(self, view: str, meas_x: np.ndarray, meas_y: np.ndarray, sigma_px: float) -> list[np.ndarray]:
        n = self.norms
        if view == "A":
            mag = np.hypot(meas_x, meas_y)
            return [render_channels(self.op_all, [meas_x, meas_y, mag], [n["measX"], n["measY"], n["magnitude"]],
                                    self.valid_min, sigma_px)]
        if view == "B":  # 正規化は A と同じ（同じ物理量なので、マーク間の差がそのまま色の差になる）
            out = []
            for rows, op in zip(self.mark_rows, self.op_mark):
                x, y = meas_x[rows], meas_y[rows]
                out.append(render_channels(op, [x, y, np.hypot(x, y)], [n["measX"], n["measY"], n["magnitude"]],
                                           self.valid_min, sigma_px))
            return out
        if view == "C":
            parts = decompose_shots(meas_x[None], meas_y[None], self.layout, self.n_shots, self.shot_index)
            keep = self.shot_valid
            tx, ty = parts["Tx"][0, keep], parts["Ty"][0, keep]
            mag, rot = parts["magnification"][0, keep], parts["rotation"][0, keep]
            ortho = np.hypot(parts["ortho_a"][0, keep], parts["ortho_b"][0, keep])
            return [
                render_channels(self.op_shot, [tx, ty, np.hypot(tx, ty)],
                                [n["shotTx"], n["shotTy"], n["shotT"]], self.valid_min, sigma_px),
                render_channels(self.op_shot, [mag, rot, ortho],
                                [n["magnification"], n["rotation"], n["ortho"]], self.valid_min, sigma_px),
            ]
        raise ValueError(f"未対応の画像化: {view}")


def fit_view_norms(meas_x: np.ndarray, meas_y: np.ndarray, layout: pd.DataFrame, shots: pd.DataFrame,
                   shot_index: np.ndarray, percentiles: tuple[float, float]) -> dict:
    """正常な Wafer の値から、各チャネルの表示範囲（1・99 パーセンタイル）を決める。"""
    parts = decompose_shots(meas_x, meas_y, layout, len(shots), shot_index)
    keep = parts["valid"]
    tx, ty = parts["Tx"][:, keep], parts["Ty"][:, keep]
    return fit_channel_norm({
        "measX": meas_x, "measY": meas_y, "magnitude": np.hypot(meas_x, meas_y),
        "shotTx": tx, "shotTy": ty, "shotT": np.hypot(tx, ty),
        "magnification": parts["magnification"][:, keep], "rotation": parts["rotation"][:, keep],
        "ortho": np.hypot(parts["ortho_a"][:, keep], parts["ortho_b"][:, keep]),
    }, percentiles)
