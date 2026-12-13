"""プロセス起因のグループ分けとFB（フィードバック補正）の模擬の共通部品。

想定する量産の流れ:
  Wafer は 成膜装置（D1～D4）→ 熱処理装置（H1～H3）→ 露光機（E1～E3）の順に通る。
  Overlay のずれ = 露光機の傾向 ＋ 成膜・熱処理による Wafer 歪み ＋ 装置のドリフト ＋ Lot・Wafer ごとのばらつき。
  露光機ではグループを必ず分ける。成膜×熱処理の 12 通りの組み合わせを、いくつのグループにまとめて FB するかを決めたい。

正解（模擬の中だけで分かる真の構造）:
  成膜 D1 と D2 はほぼ同じ歪み、熱処理 H1 と H2 はほぼ同じ歪み。D3×H3 だけは組み合わせで追加の歪みが出る。
  → 真に違うプロセスのグループは 3（成膜の種類）× 2（熱処理の種類）= 6 個。

FB のモデル（露光機で補正できる項）:
  Wafer 面の Fringe Zernike Z1～Z16（X・Y それぞれ）＋ Shot 内の 1次の項（倍率・回転・直交度、全 Shot 共通）。
  これで表せない成分（外周の急な変化など）は、どうグループを分けても残る。
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SHOT4_DIR = HERE.parent / "shot4_channels"
sys.path.insert(0, str(SHOT4_DIR))
from shot4_common import (SYNTH_DIR, Shot4Config, ViewRenderer, fit_view_norms, fringe_zernike,  # noqa: E402,F401
                          intrafield_displacement, make_layout, random_mixture, shot_base_params, shot_table)

WORK_DIR = HERE / "work"          # 大きな中間ファイル（Git 管理外）
RESULT_DIR = HERE / "results"     # 結果の表・図（Git 管理）
FIGURE_DIR = RESULT_DIR / "figures"

EXPOSURE_TOOLS = ["E1", "E2", "E3"]
DEPOSITION_TOOLS = ["D1", "D2", "D3", "D4"]
ANNEAL_TOOLS = ["H1", "H2", "H3"]
COMBOS = [(d, h) for d in DEPOSITION_TOOLS for h in ANNEAL_TOOLS]          # 成膜×熱処理の 12 通り
COMBO_NAMES = [f"{d}{h}" for d, h in COMBOS]
TRUE_DEPOSITION_CLASS = {"D1": 0, "D2": 0, "D3": 1, "D4": 2}
TRUE_ANNEAL_CLASS = {"H1": 0, "H2": 0, "H3": 1}


def true_group(combo: tuple[str, str]) -> int:
    return TRUE_DEPOSITION_CLASS[combo[0]] * 2 + TRUE_ANNEAL_CLASS[combo[1]]


@dataclass
class ProcessConfig:
    seed: int = 20261215
    # 学習期間（グループ分けを決めるための計測。Lot ごとに全 Wafer を計測）
    learning_lots_per_cell: int = 10        # 露光機×組み合わせ 36 通りそれぞれの Lot 数
    learning_wafers_per_lot: int = 8
    # 量産期間（FB を回す期間。Lot ごとに一部の Wafer だけ計測）
    production_lots: int = 720
    wafers_per_lot: int = 25
    measured_per_lot: int = 2
    # 露光機の傾向 [nm]（16モードから 12 個）と Shot 成分の倍率
    exposure_n_modes: int = 12
    exposure_coef_nm: tuple[float, float] = (1.0, 4.0)
    exposure_shot_scale: tuple[float, ...] = (1.0, 0.8, 1.2)
    # Wafer・Lot ごとのばらつき
    wafer_n_modes: tuple[int, int] = (10, 16)
    wafer_coef_nm: tuple[float, float] = (0.3, 2.0)
    wafer_shot_sd_ppm: float = 0.02
    lot_coef_sd_nm: float = 0.3
    measurement_noise_nm: float = 1.0
    # ドリフト（Lot が1つ流れるごとに、前の値を少し戻しながら揺らぐ。FB の基底の係数に対して）
    # 戻りの強さ drift_memory=0.98 のとき、揺らぎの大きさは1歩の約5倍で頭打ちになる
    exposure_drift_sd_nm: float = 0.04
    process_drift_sd_nm: float = 0.02
    drift_memory: float = 0.98
    # FB の更新（指数加重移動平均の重み）
    ewma_lambda: float = 0.4
    # FB で補正できる項
    fb_zernike_terms: tuple[int, ...] = tuple(range(1, 17))
    base: Shot4Config = field(default_factory=Shot4Config)


# ---------------------------------------------------------------------------
# 基底（FB で補正できる項）と、成膜・熱処理の歪み
# ---------------------------------------------------------------------------
class Geometry:
    def __init__(self, config: ProcessConfig):
        self.config = config
        self.layout = make_layout(config.base.base)
        self.shots, self.shot_index = shot_table(self.layout)
        self.points = self.layout[["Mark_PosX", "Mark_PosY"]].to_numpy()
        self.target = self.layout[["Target_PosX", "Target_PosY"]].to_numpy()
        self.radius = config.base.base.wafer_radius_mm
        self.u, self.v = self.points[:, 0] / self.radius, self.points[:, 1] / self.radius
        zernike = np.stack([fringe_zernike(j, self.u, self.v) for j in config.fb_zernike_terms], axis=1)
        # X の基底: Zernike ＋ tx・ty（Shot 内の 1次）、Y も同じ形
        self.fb_basis = np.column_stack([zernike, self.target])                   # (n_points, 18)
        self.fb_pinv = np.linalg.pinv(self.fb_basis)
        self.n_fb = self.fb_basis.shape[1]

    def zernike(self, j: int) -> np.ndarray:
        return fringe_zernike(j, self.u, self.v)

    def from_coef(self, coef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """FB の係数 (..., 2*n_fb) → (dx, dy)。"""
        return coef[..., :self.n_fb] @ self.fb_basis.T, coef[..., self.n_fb:] @ self.fb_basis.T

    def to_coef(self, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        return np.concatenate([dx @ self.fb_pinv.T, dy @ self.fb_pinv.T], axis=-1)


def terms_field(geo: Geometry, terms: list[tuple[str, int, float]]) -> tuple[np.ndarray, np.ndarray]:
    dx, dy = np.zeros(len(geo.points)), np.zeros(len(geo.points))
    for axis, j, coef in terms:
        if axis == "X":
            dx += coef * geo.zernike(j)
        else:
            dy += coef * geo.zernike(j)
    return dx, dy


def edge_rolloff(geo: Geometry, amp: float, start: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """外周だけ半径方向に急に変わる歪み（Z16 までの FB では補正しきれない成分）。"""
    rho = np.hypot(geo.u, geo.v)
    theta = np.arctan2(geo.v, geo.u)
    profile = amp * np.clip((rho - start) / (1 - start), 0, None) ** 2
    return profile * np.cos(theta), profile * np.sin(theta)


def deposition_field(geo: Geometry, tool: str) -> tuple[np.ndarray, np.ndarray]:
    """成膜の膜応力による Wafer 歪み。D1 と D2 はほぼ同じ。"""
    expand = [("X", 2, 3.0), ("Y", 3, 3.0), ("X", 7, 1.5), ("Y", 8, 1.5)]   # 等方的な伸び＋3次の半径方向
    if tool == "D1":
        return terms_field(geo, expand)
    if tool == "D2":
        dx, dy = terms_field(geo, [(a, j, c * 1.05) for a, j, c in expand] + [("X", 5, 0.2)])
        return dx, dy
    if tool == "D3":  # 異方的な伸び＋鞍形
        return terms_field(geo, [("X", 2, 2.5), ("Y", 3, -2.5), ("X", 6, 1.5), ("Y", 5, -1.0)])
    if tool == "D4":  # 弱い伸び＋外周の急な変化（一部は補正できない）
        dx, dy = terms_field(geo, [("X", 2, 1.0), ("Y", 3, 1.0)])
        ex, ey = edge_rolloff(geo, 4.0)
        return dx + ex, dy + ey
    raise ValueError(tool)


def anneal_field(geo: Geometry, tool: str) -> tuple[np.ndarray, np.ndarray]:
    """熱処理による歪み。H1 と H2 はほぼ同じ（H2 にごく小さな差）。H3 は 3回対称の歪み＋Shot 倍率。"""
    if tool == "H1":
        return np.zeros(len(geo.points)), np.zeros(len(geo.points))
    if tool == "H2":
        return terms_field(geo, [("X", 4, 0.2)])
    if tool == "H3":
        dx, dy = terms_field(geo, [("X", 10, 2.0), ("Y", 11, 2.0)])
        mag = 0.08  # Shot 内の倍率 [ppm]
        return dx + mag * geo.target[:, 0], dy + mag * geo.target[:, 1]
    raise ValueError(tool)


def interaction_field(geo: Geometry, d: str, h: str) -> tuple[np.ndarray, np.ndarray]:
    if d == "D3" and h == "H3":  # 組み合わせで初めて出る歪み
        return terms_field(geo, [("X", 9, 1.5)])
    return np.zeros(len(geo.points)), np.zeros(len(geo.points))


def exposure_fields(geo: Geometry, config: ProcessConfig, rng: np.random.Generator) -> list[tuple]:
    zernike_indices = list(config.base.base.zernike_indices)
    n_modes = 2 * len(zernike_indices)
    field_xy = geo.shots[["Field_PosX", "Field_PosY"]].to_numpy()
    out = []
    for e, scale in enumerate(config.exposure_shot_scale):
        coef = random_mixture(rng, n_modes, config.exposure_n_modes, config.exposure_coef_nm)
        dx, dy = np.zeros(len(geo.points)), np.zeros(len(geo.points))
        for k, j in enumerate(zernike_indices):
            dx += coef[k] * geo.zernike(j)
            dy += coef[len(zernike_indices) + k] * geo.zernike(j)
        intra = scale * shot_base_params(e % 2, field_xy, geo.radius)
        sx, sy = intrafield_displacement(intra, geo.shot_index, geo.target)
        out.append((dx + sx, dy + sy))
    return out


# ---------------------------------------------------------------------------
# Lot の並びを作る（学習期間 → 量産期間）
# ---------------------------------------------------------------------------
def simulate(config: ProcessConfig) -> dict:
    rng = np.random.default_rng(config.seed)
    geo = Geometry(config)
    n_points, n_fb2 = len(geo.points), 2 * geo.n_fb
    exposure = exposure_fields(geo, config, rng)
    process = {(d, h): tuple(a + b + c for a, b, c in zip(deposition_field(geo, d), anneal_field(geo, h),
                                                          interaction_field(geo, d, h)))
               for d, h in COMBOS}
    zernike_indices = list(config.base.base.zernike_indices)
    n_modes = 2 * len(zernike_indices)
    mode_basis = np.stack([geo.zernike(j) for j in zernike_indices], axis=1)     # (n_points, 8)

    learning = [(e, c) for e in range(len(EXPOSURE_TOOLS)) for c in range(len(COMBOS))] * config.learning_lots_per_cell
    learning = [learning[i] for i in rng.permutation(len(learning))]
    production = [(int(rng.integers(len(EXPOSURE_TOOLS))), int(rng.integers(len(COMBOS))))
                  for _ in range(config.production_lots)]

    # Shot 内の 1次の項の係数は nm/mm なので、角のマーク（約17mm）で同じ nm になるよう小さくする
    corner_mm = float(np.max(np.hypot(geo.target[:, 0], geo.target[:, 1])))
    drift_scale = np.ones(geo.n_fb)
    drift_scale[-2:] = 1 / corner_mm
    drift_scale = np.tile(drift_scale, 2)
    drift_exposure = np.zeros((len(EXPOSURE_TOOLS), n_fb2))
    drift_deposition = np.zeros((len(DEPOSITION_TOOLS), n_fb2))
    drift_anneal = np.zeros((len(ANNEAL_TOOLS), n_fb2))
    lots, true_x, true_y, meas_x, meas_y, wafer_lot, wafer_measured = [], [], [], [], [], [], []
    for lot_no, (e, c) in enumerate(learning + production):
        phase = "learning" if lot_no < len(learning) else "production"
        # 時間が進むので、すべての装置がドリフトする
        drift_exposure = config.drift_memory * drift_exposure + rng.normal(0, config.exposure_drift_sd_nm, drift_exposure.shape) * drift_scale
        drift_deposition = config.drift_memory * drift_deposition + rng.normal(0, config.process_drift_sd_nm, drift_deposition.shape) * drift_scale
        drift_anneal = config.drift_memory * drift_anneal + rng.normal(0, config.process_drift_sd_nm, drift_anneal.shape) * drift_scale
        d, h = COMBOS[c]
        drift = drift_exposure[e] + drift_deposition[DEPOSITION_TOOLS.index(d)] + drift_anneal[ANNEAL_TOOLS.index(h)]
        lot_coef = rng.normal(0, config.lot_coef_sd_nm, n_modes)
        base_x = exposure[e][0] + process[(d, h)][0] + geo.from_coef(drift)[0] + mode_basis @ lot_coef[:8]
        base_y = exposure[e][1] + process[(d, h)][1] + geo.from_coef(drift)[1] + mode_basis @ lot_coef[8:]
        n_wafers = config.learning_wafers_per_lot if phase == "learning" else config.wafers_per_lot
        n_measured = n_wafers if phase == "learning" else config.measured_per_lot
        for w in range(n_wafers):
            n_pick = rng.integers(config.wafer_n_modes[0], config.wafer_n_modes[1] + 1)
            coef = random_mixture(rng, n_modes, n_pick, config.wafer_coef_nm)
            intra = rng.normal(0, config.wafer_shot_sd_ppm, size=(len(geo.shots), 4))
            sx, sy = intrafield_displacement(intra, geo.shot_index, geo.target)
            tx = base_x + mode_basis @ coef[:8] + sx
            ty = base_y + mode_basis @ coef[8:] + sy
            true_x.append(tx)
            true_y.append(ty)
            measured = w < n_measured
            noise = rng.normal(0, config.measurement_noise_nm, (2, n_points))
            meas_x.append(tx + noise[0] if measured else np.full(n_points, np.nan))
            meas_y.append(ty + noise[1] if measured else np.full(n_points, np.nan))
            wafer_lot.append(lot_no)
            wafer_measured.append(measured)
        lots.append({"lot": lot_no, "phase": phase, "exposure": EXPOSURE_TOOLS[e], "deposition": d, "anneal": h,
                     "combo": COMBO_NAMES[c], "combo_id": c, "true_group": true_group((d, h))})
    return {"geo": geo, "lots": pd.DataFrame(lots),
            "true_x": np.array(true_x, np.float32), "true_y": np.array(true_y, np.float32),
            "meas_x": np.array(meas_x, np.float32), "meas_y": np.array(meas_y, np.float32),
            "wafer_lot": np.array(wafer_lot), "wafer_measured": np.array(wafer_measured)}


def save_config(config: ProcessConfig, path: Path) -> None:
    path.write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8")


def ovl_m3s(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Wafer ごとの |平均|＋3σ [nm]。X と Y の大きい方。"""
    mx = np.abs(dx.mean(axis=-1)) + 3 * dx.std(axis=-1)
    my = np.abs(dy.mean(axis=-1)) + 3 * dy.std(axis=-1)
    return np.maximum(mx, my)
