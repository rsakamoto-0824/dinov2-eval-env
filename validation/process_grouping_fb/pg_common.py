"""プロセス起因のグループ分けとFB（フィードバック補正）の模擬の共通部品。

想定する量産の流れ:
  Wafer は 成膜のチャンバー → 熱処理のチャンバー → 露光機（E1～E3）の順に通る。
  Overlay のずれ = 露光機の傾向 ＋ 成膜・熱処理による Wafer 歪み ＋ 装置のドリフト ＋ Lot・Wafer ごとのばらつき。
  露光機ではグループを必ず分ける。成膜×熱処理のチャンバーの組み合わせ（5×4＝20通り）を、
  人が指定した数のグループにまとめて FB する。

チャンバー間の違い（量産でよく起きる形）:
  同じ装置のチャンバーどうしは、歪みの「形」は同じで、向きだけが違うことが多い（回転・反転）。
    成膜 D1: C1 と C3 は同じ、C2 は C1 を 180° 回転した形
    成膜 D2: C2 は C1 を左右反転した形
    熱処理 H1: C2 は C1 を 90° 回転した形
    熱処理 H2: C1 と C2 は同じ
  回転・反転した歪みは、FB では「別の補正値」が必要になる（同じグループにすると補正が打ち消し合う）。
  → 真に違うグループは 成膜 4 種（D1-C1/C3、D1-C2、D2-C1、D2-C2）× 熱処理 3 種（H1-C1、H1-C2、H2）＝ 12 個。

FB のモデル（露光機で補正できる項）:
  Wafer 面の Fringe Zernike Z1～Z16（X・Y それぞれ）＋ Shot 内の 1次の項（倍率・回転・直交度、全 Shot 共通）。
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
# チャンバー: (名前, 元の形, 向きの変え方)。向きは "none"・"rot90"・"rot180"・"mirror"（左右反転）
DEPOSITION_CHAMBERS = [("D1-C1", "P_D1", "none"), ("D1-C2", "P_D1", "rot180"), ("D1-C3", "P_D1", "none"),
                       ("D2-C1", "P_D2", "none"), ("D2-C2", "P_D2", "mirror")]
ANNEAL_CHAMBERS = [("H1-C1", "P_H1", "none"), ("H1-C2", "P_H1", "rot90"),
                   ("H2-C1", "P_H2", "none"), ("H2-C2", "P_H2", "none")]
DEPOSITION_NAMES = [c[0] for c in DEPOSITION_CHAMBERS]
ANNEAL_NAMES = [c[0] for c in ANNEAL_CHAMBERS]
COMBOS = [(d, h) for d in DEPOSITION_NAMES for h in ANNEAL_NAMES]       # 20 通り
COMBO_NAMES = [f"{d}×{h}" for d, h in COMBOS]
TRUE_DEPOSITION_CLASS = {"D1-C1": 0, "D1-C3": 0, "D1-C2": 1, "D2-C1": 2, "D2-C2": 3}
TRUE_ANNEAL_CLASS = {"H1-C1": 0, "H1-C2": 1, "H2-C1": 2, "H2-C2": 2}
N_TRUE_GROUPS = 4 * 3
TRANSFORM_LABELS = {"none": "基準", "rot90": "90°回転", "rot180": "180°回転", "mirror": "左右反転"}

# 元の形（Zernike の項: (成分, 番号, 係数 nm)）。回転・反転で形が変わるよう、向きのある項を含める
BASE_PATTERNS = {
    "P_D1": [("X", 2, 2.0), ("Y", 3, 2.0), ("X", 4, 1.8), ("Y", 6, 1.5), ("X", 7, 1.2), ("Y", 9, -1.0)],
    "P_D2": [("X", 5, 2.0), ("Y", 6, 1.2), ("X", 3, 1.5), ("Y", 4, -1.2), ("X", 8, 1.0)],
    "P_H1": [("X", 10, 1.5), ("Y", 11, 1.0), ("X", 6, 1.2), ("Y", 2, 1.0), ("X", 9, 0.8)],
    "P_H2": [("X", 4, 1.0), ("Y", 9, 0.8)],
}
CHAMBER_SMALL_DIFF_NM = 0.1   # 「同じ」チャンバーどうしにも入れる、ごく小さな個体差


def true_group(combo: tuple[str, str]) -> int:
    return TRUE_DEPOSITION_CLASS[combo[0]] * 3 + TRUE_ANNEAL_CLASS[combo[1]]


@dataclass
class ProcessConfig:
    seed: int = 20261216
    # 学習期間（グループ分けを決めるための計測。Lot ごとに全 Wafer を計測）
    learning_lots_per_cell: int = 6         # 露光機×組み合わせ 60 通りそれぞれの Lot 数
    learning_wafers_per_lot: int = 8
    # 量産期間（FB を回す期間。Lot ごとに一部の Wafer だけ計測）
    production_lots: int = 1200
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
    # 熱処理 H2 の Shot 内の倍率 [ppm]（回転・反転しても変わらない成分）
    anneal_h2_shot_mag_ppm: float = 0.06
    # FB の更新（指数加重移動平均の重み）
    ewma_lambda: float = 0.4
    # FB で補正できる項
    fb_zernike_terms: tuple[int, ...] = tuple(range(1, 17))
    base: Shot4Config = field(default_factory=Shot4Config)


# ---------------------------------------------------------------------------
# 基底（FB で補正できる項）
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


# ---------------------------------------------------------------------------
# チャンバーの歪み（元の形を回転・反転する）
# ---------------------------------------------------------------------------
def pattern_field(terms: list[tuple[str, int, float]], u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx, dy = np.zeros_like(u), np.zeros_like(u)
    for axis, j, coef in terms:
        value = coef * fringe_zernike(j, u, v)
        if axis == "X":
            dx += value
        else:
            dy += value
    return dx, dy


def transformed_field(terms, transform: str, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wafer を回転・反転したときの歪み。位置を逆に戻して元の形を読み、ずれの向きも回す。"""
    if transform == "none":
        return pattern_field(terms, u, v)
    if transform == "mirror":   # x → −x の左右反転
        dx, dy = pattern_field(terms, -u, v)
        return -dx, dy
    angle = {"rot90": np.pi / 2, "rot180": np.pi}[transform]
    cos, sin = np.cos(angle), np.sin(angle)
    back_u, back_v = cos * u + sin * v, -sin * u + cos * v        # 回転を戻した位置
    dx, dy = pattern_field(terms, back_u, back_v)
    return cos * dx - sin * dy, sin * dx + cos * dy


def chamber_field(geo: Geometry, config: ProcessConfig, chamber: tuple[str, str, str],
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    name, pattern, transform = chamber
    dx, dy = transformed_field(BASE_PATTERNS[pattern], transform, geo.u, geo.v)
    # 同じ形のチャンバーにも、ごく小さな個体差を入れる（完全に同じにはしない）
    small = rng.normal(0, CHAMBER_SMALL_DIFF_NM, (2, 8))
    for k, j in enumerate(range(2, 10)):
        dx += small[0, k] * geo.zernike(j)
        dy += small[1, k] * geo.zernike(j)
    if pattern == "P_H2":
        mag = config.anneal_h2_shot_mag_ppm
        dx, dy = dx + mag * geo.target[:, 0], dy + mag * geo.target[:, 1]
    return dx, dy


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


def chamber_fields(geo: Geometry, config: ProcessConfig) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(config.seed + 1)
    return {c[0]: chamber_field(geo, config, c, rng) for c in DEPOSITION_CHAMBERS + ANNEAL_CHAMBERS}


# ---------------------------------------------------------------------------
# Lot の並びを作る（学習期間 → 量産期間）
# ---------------------------------------------------------------------------
def simulate(config: ProcessConfig) -> dict:
    rng = np.random.default_rng(config.seed)
    geo = Geometry(config)
    n_points, n_fb2 = len(geo.points), 2 * geo.n_fb
    exposure = exposure_fields(geo, config, rng)
    chambers = chamber_fields(geo, config)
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
    drift = {name: np.zeros(n_fb2) for name in EXPOSURE_TOOLS + DEPOSITION_NAMES + ANNEAL_NAMES}
    lots, true_x, true_y, meas_x, meas_y, wafer_lot, wafer_measured = [], [], [], [], [], [], []
    for lot_no, (e, c) in enumerate(learning + production):
        phase = "learning" if lot_no < len(learning) else "production"
        # 時間が進むので、すべての装置がドリフトする（チャンバーごとに別々に揺らぐ）
        for name in drift:
            sd = config.exposure_drift_sd_nm if name in EXPOSURE_TOOLS else config.process_drift_sd_nm
            drift[name] = config.drift_memory * drift[name] + rng.normal(0, sd, n_fb2) * drift_scale
        d, h = COMBOS[c]
        total_drift = drift[EXPOSURE_TOOLS[e]] + drift[d] + drift[h]
        drift_x, drift_y = geo.from_coef(total_drift)
        lot_coef = rng.normal(0, config.lot_coef_sd_nm, n_modes)
        base_x = exposure[e][0] + chambers[d][0] + chambers[h][0] + drift_x + mode_basis @ lot_coef[:8]
        base_y = exposure[e][1] + chambers[d][1] + chambers[h][1] + drift_y + mode_basis @ lot_coef[8:]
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
    return {"geo": geo, "lots": pd.DataFrame(lots), "chambers": chambers,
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
