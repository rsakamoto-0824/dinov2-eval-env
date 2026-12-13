"""手順2: 合成 Wafer を画像化し、DINOv2-S/14-reg の特徴量を層・トークンごとに取り出す。

画像の作り方（パス）は4通り:
  raw_s0   測定値をそのまま（平滑化なし）
  raw_s8   測定値を σ 8 画素で平滑化（局所的な傾向を残す程度）
  raw_s24  測定値を σ 24 画素で平滑化（前回の検証で Zernike の分類に最良だった強さ）
  resid_s8 Wafer ごとに Zernike Z1～Z16 を当てはめて引いた残差を、σ 8 画素で平滑化
保存する特徴量: 第3・6・9・12層の CLS とパッチ平均、最終層の register 4個、28×28 の縮小画像。
raw_s8 と resid_s8 では、場所ごとの反応を見るために一部の Wafer の最終層パッチトークン（16×16）も保存する。

使い方: python m2_extract.py [パス名 ...]   （省略時は4通りすべて）
出力  : work/features_<パス名>.npz, work/patch_tokens_<パス名>.npz
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from mixed_common import RESULT_DIR, SYNTH_DIR, WORK_DIR, MixedConfig, build_operator, render_uint8

sys.path.insert(0, str(SYNTH_DIR))
from step2_extract import BATCH_SIZE, IMAGENET_MEAN, IMAGENET_STD, SMALL_IMAGE_SIZE, load_dinov2, select_device  # noqa: E402

PASSES = {  # パス名: (使う値, 平滑化 σ [画素])
    "raw_s0": ("raw", 0),
    "raw_s8": ("raw", 8),
    "raw_s24": ("raw", 24),
    "resid_s8": ("residual", 8),
}
LAYERS = [2, 5, 8, 11]          # 0 始まりのブロック番号（＝第3・6・9・12層）
PATCH_TOKEN_PASSES = ["raw_s8", "resid_s8"]
PATCH_SUBSET_NONE = 600         # 場所ごとの反応を見るための一部の Wafer（異常なし）
PATCH_SUBSET_PER_TYPE = 60      # 同（異常の種類ごと）
SUBSET_SEED = 1


class WaferImages(Dataset):
    def __init__(self, values_x, values_y, op, norm, valid_min, sigma):
        self.values_x, self.values_y, self.op, self.norm = values_x, values_y, op, norm
        self.valid_min, self.sigma = valid_min, sigma

    def __len__(self) -> int:
        return len(self.values_x)

    def __getitem__(self, index: int) -> dict:
        image = render_uint8(self.op, self.values_x[index], self.values_y[index], self.norm, self.valid_min, self.sigma)
        tensor = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)
        small = torch.nn.functional.adaptive_avg_pool2d(tensor[None], SMALL_IMAGE_SIZE)[0]
        return {"image": (tensor - IMAGENET_MEAN) / IMAGENET_STD, "small": small.flatten(), "index": index}


def forward_layers(model, images: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
    """指定した層の出力（norm をかけたもの）を返す。DINOv2 の get_intermediate_layers と同じ計算。"""
    assert not model.chunked_blocks
    tokens = model.prepare_tokens_with_masks(images)
    outputs = []
    for block_index, block in enumerate(model.blocks):
        tokens = block(tokens)
        if block_index in LAYERS:
            outputs.append(model.norm(tokens))
    return outputs, outputs[-1]


def patch_subset(answer: pd.DataFrame) -> np.ndarray:
    rng = np.random.default_rng(SUBSET_SEED)
    picks = []
    for kind, part in answer.groupby("anomaly_type", sort=False):
        size = PATCH_SUBSET_NONE if kind == "none" else PATCH_SUBSET_PER_TYPE
        picks.append(rng.choice(part.index.to_numpy(), size, replace=False))
    return np.sort(np.concatenate(picks))


def extract(pass_name: str, model, device, data, answer: pd.DataFrame, config: MixedConfig) -> None:
    source, sigma = PASSES[pass_name]
    values_x = data["meas_x"] if source == "raw" else data["residual_x"]
    values_y = data["meas_y"] if source == "raw" else data["residual_y"]
    norm = json.loads((RESULT_DIR / f"normalization_{source}.json").read_text(encoding="utf-8"))
    op = build_operator(data["points"], config.base.image_size, config.base.wafer_radius_mm, "linear")
    loader = DataLoader(WaferImages(values_x, values_y, op, norm, config.base.valid_pixel_min, sigma),
                        batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    n_reg = model.num_register_tokens
    subset = set(patch_subset(answer).tolist()) if pass_name in PATCH_TOKEN_PASSES else set()
    store = {f"{kind}_L{layer + 1}": [] for layer in LAYERS for kind in ("cls", "patch")}
    store.update({f"reg{r}": [] for r in range(n_reg)})
    store["small"] = []
    patch_tokens, patch_index = [], []
    started = time.time()
    with torch.inference_mode():
        for step, batch in enumerate(loader):
            outputs, last = forward_layers(model, batch["image"].to(device))
            for layer, out in zip(LAYERS, outputs):
                store[f"cls_L{layer + 1}"].append(out[:, 0].float().cpu().numpy())
                store[f"patch_L{layer + 1}"].append(out[:, 1 + n_reg:].mean(1).float().cpu().numpy())
            for r in range(n_reg):
                store[f"reg{r}"].append(last[:, 1 + r].float().cpu().numpy())
            store["small"].append(batch["small"].numpy())
            for row, index in enumerate(batch["index"].tolist()):
                if index in subset:
                    patch_tokens.append(last[row, 1 + n_reg:].half().cpu().numpy())
                    patch_index.append(index)
            if step % 50 == 0:
                print(f"  {pass_name}: {step * BATCH_SIZE}/{len(values_x)}  {time.time() - started:.0f}s", flush=True)
    np.savez(WORK_DIR / f"features_{pass_name}.npz", **{k: np.concatenate(v) for k, v in store.items()})
    if patch_tokens:
        np.savez(WORK_DIR / f"patch_tokens_{pass_name}.npz", tokens=np.stack(patch_tokens), index=np.array(patch_index))
    print(f"{pass_name}: 完了 {time.time() - started:.0f}s", flush=True)


def main() -> int:
    names = sys.argv[1:] or list(PASSES)
    config = MixedConfig()
    data = dict(np.load(WORK_DIR / "mixed.npz"))
    answer = pd.read_csv(RESULT_DIR / "answer_key.csv")
    device = select_device()
    model = load_dinov2("cpu").to(device).eval()
    for name in names:
        if (WORK_DIR / f"features_{name}.npz").exists():
            print(f"{name}: 保存済みのため飛ばします")
            continue
        extract(name, model, device, data, answer, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
