"""手順2: 画像化 A・B・C と平滑化 σ（0・8 画素）の組ごとに、DINOv2-S/14-reg の特徴量を取り出す。

保存する特徴量: 第3・6・9・12層の CLS とパッチ平均。形は (Wafer数, 画像の枚数, 384)。
  A は1枚、B はマーク1～4の4枚、C は Shot中心のずれ・Shot内の倍率と回転の2枚。

使い方: python s2_extract.py [組の名前 ...]   （例: A_s0 B_s8。省略時はすべて）
出力  : work/features_<画像化>_s<σ>.npz
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from shot4_common import RESULT_DIR, SYNTH_DIR, WORK_DIR, Shot4Config, ViewRenderer

sys.path.insert(0, str(SYNTH_DIR))
from step2_extract import BATCH_SIZE, IMAGENET_MEAN, IMAGENET_STD, load_dinov2, select_device  # noqa: E402

VIEWS = {"A": 1, "B": 4, "C": 2}   # 画像化: 1 Wafer あたりの画像の枚数
SIGMAS_PX = [0, 8]
LAYERS = [2, 5, 8, 11]             # 0 始まりのブロック番号（＝第3・6・9・12層）


def run_names() -> list[str]:
    return [f"{view}_s{sigma}" for sigma in SIGMAS_PX for view in VIEWS]


class ViewImages(Dataset):
    """(Wafer, 画像番号) を1件として、画像を1枚ずつ返す。"""

    def __init__(self, renderer: ViewRenderer, meas_x, meas_y, view: str, sigma: float):
        self.renderer, self.meas_x, self.meas_y, self.view, self.sigma = renderer, meas_x, meas_y, view, sigma
        self.n_images = VIEWS[view]

    def __len__(self) -> int:
        return len(self.meas_x)

    def __getitem__(self, wafer: int) -> dict:
        images = self.renderer.images(self.view, self.meas_x[wafer], self.meas_y[wafer], self.sigma)
        tensor = torch.from_numpy(np.stack(images).astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        return {"image": (tensor - IMAGENET_MEAN) / IMAGENET_STD, "wafer": wafer}


def forward_layers(model, images: torch.Tensor) -> list[torch.Tensor]:
    """指定した層の出力（norm をかけたもの）。DINOv2 の get_intermediate_layers と同じ計算。"""
    assert not model.chunked_blocks
    tokens = model.prepare_tokens_with_masks(images)
    outputs = []
    for block_index, block in enumerate(model.blocks):
        tokens = block(tokens)
        if block_index in LAYERS:
            outputs.append(model.norm(tokens))
        if block_index >= max(LAYERS):
            break
    return outputs


def extract(name: str, model, device, renderer: ViewRenderer, data) -> None:
    view, sigma = name.split("_s")[0], float(name.split("_s")[1])
    n_images = VIEWS[view]
    batch_wafers = max(1, BATCH_SIZE // n_images)
    loader = DataLoader(ViewImages(renderer, data["meas_x"], data["meas_y"], view, sigma),
                        batch_size=batch_wafers, shuffle=False, num_workers=0)
    n_reg = model.num_register_tokens
    store = {f"{kind}_L{layer + 1}": [] for layer in LAYERS for kind in ("cls", "patch")}
    started = time.time()
    with torch.inference_mode():
        for step, batch in enumerate(loader):
            images = batch["image"]                      # (wafers, n_images, 3, H, W)
            n_w = images.shape[0]
            outputs = forward_layers(model, images.flatten(0, 1).to(device))
            for layer, out in zip(LAYERS, outputs):
                store[f"cls_L{layer + 1}"].append(out[:, 0].float().cpu().numpy().reshape(n_w, n_images, -1))
                store[f"patch_L{layer + 1}"].append(
                    out[:, 1 + n_reg:].mean(1).float().cpu().numpy().reshape(n_w, n_images, -1))
            if step % 40 == 0:
                print(f"  {name}: {step * batch_wafers}/{len(data['meas_x'])}  {time.time() - started:.0f}s", flush=True)
    np.savez(WORK_DIR / f"features_{name}.npz", **{k: np.concatenate(v) for k, v in store.items()})
    print(f"{name}: 完了 {time.time() - started:.0f}s", flush=True)


def main() -> int:
    names = sys.argv[1:] or run_names()
    config = Shot4Config()
    data = dict(np.load(WORK_DIR / "shot4.npz"))
    layout = pd.read_csv(RESULT_DIR / "layout.csv")
    shots = pd.read_csv(RESULT_DIR / "shots.csv")
    norms = json.loads((RESULT_DIR / "normalization.json").read_text(encoding="utf-8"))
    renderer = ViewRenderer(layout, shots, data["shot_index"], norms, config)
    device = select_device()
    model = load_dinov2("cpu").to(device).eval()
    for name in names:
        if (WORK_DIR / f"features_{name}.npz").exists():
            print(f"{name}: 保存済みのため飛ばします")
            continue
        extract(name, model, device, renderer, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
