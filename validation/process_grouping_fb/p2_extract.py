"""手順2: 学習期間に計測した Wafer（2,880枚）を画像化し、DINOv2 の特徴量を取り出す。

露光機ごとの傾向はグループを必ず分けるので、画像にする前に「露光機ごとの平均」を引き、
成膜・熱処理による違いだけが見えるようにする。画像化は検証 shot4_channels と同じ A・B・C（σ8）。

使い方: python p2_extract.py
出力  : work/learning_values.npz, work/features_<画像化>.npz, results/normalization.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from pg_common import EXPOSURE_TOOLS, RESULT_DIR, SHOT4_DIR, WORK_DIR, ProcessConfig, ViewRenderer, fit_view_norms

sys.path.insert(0, str(SHOT4_DIR))
from s2_extract import LAYERS, VIEWS, ViewImages, forward_layers  # noqa: E402
from step2_extract import BATCH_SIZE, load_dinov2, select_device  # noqa: E402

SIGMA_PX = 8


def learning_values() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """学習期間の計測値から、露光機ごとの平均を引いた値を返す。"""
    data = np.load(WORK_DIR / "process.npz")
    lots = pd.read_csv(RESULT_DIR / "lots.csv")
    wafer_lot, measured = data["wafer_lot"], data["wafer_measured"]
    learning_lot = lots.loc[lots["phase"] == "learning", "lot"].to_numpy()
    rows = np.flatnonzero(np.isin(wafer_lot, learning_lot) & measured)
    info = lots.set_index("lot").loc[wafer_lot[rows]].reset_index()
    info["wafer_row"] = rows
    values_x = data["meas_x"][rows].astype(np.float64)
    values_y = data["meas_y"][rows].astype(np.float64)
    for tool in EXPOSURE_TOOLS:
        mask = (info["exposure"] == tool).to_numpy()
        values_x[mask] -= values_x[mask].mean(axis=0)
        values_y[mask] -= values_y[mask].mean(axis=0)
    return values_x, values_y, info


def main() -> int:
    config = ProcessConfig()
    values_x, values_y, info = learning_values()
    np.savez(WORK_DIR / "learning_values.npz", values_x=values_x, values_y=values_y)
    info.to_csv(WORK_DIR / "learning_info.csv", index=False)
    layout = pd.read_csv(RESULT_DIR / "layout.csv")
    shots = pd.read_csv(RESULT_DIR / "shots.csv")
    shot_index = np.searchsorted(shots["ShotNo"].to_numpy(), layout["ShotNo"].to_numpy())
    norms = fit_view_norms(values_x, values_y, layout, shots, shot_index, config.base.base.percentiles)
    (RESULT_DIR / "normalization.json").write_text(json.dumps(norms, indent=2), encoding="utf-8")
    renderer = ViewRenderer(layout, shots, shot_index, norms, config.base)
    device = select_device()
    model = load_dinov2("cpu").to(device).eval()
    n_reg = model.num_register_tokens
    for view, n_images in VIEWS.items():
        path = WORK_DIR / f"features_{view}.npz"
        if path.exists():
            print(f"{view}: 保存済みのため飛ばします")
            continue
        loader = DataLoader(ViewImages(renderer, values_x, values_y, view, SIGMA_PX),
                            batch_size=max(1, BATCH_SIZE // n_images), shuffle=False, num_workers=0)
        store = {f"{kind}_L{layer + 1}": [] for layer in LAYERS for kind in ("cls", "patch")}
        started = time.time()
        with torch.inference_mode():
            for batch in loader:
                images = batch["image"]
                n_w = images.shape[0]
                outputs = forward_layers(model, images.flatten(0, 1).to(device))
                for layer, out in zip(LAYERS, outputs):
                    store[f"cls_L{layer + 1}"].append(out[:, 0].float().cpu().numpy().reshape(n_w, n_images, -1))
                    store[f"patch_L{layer + 1}"].append(
                        out[:, 1 + n_reg:].mean(1).float().cpu().numpy().reshape(n_w, n_images, -1))
        np.savez(path, **{k: np.concatenate(v) for k, v in store.items()})
        print(f"{view}: 完了 {time.time() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
