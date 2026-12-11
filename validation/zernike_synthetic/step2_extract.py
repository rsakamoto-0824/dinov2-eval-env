"""手順2: 合成 Wafer を画像化し、DINOv2-S/14-reg（freeze）で特徴量を取り出す。

補間の方式（none / nearest / linear）ごとに、CLS・register 平均・patch 平均を保存する。
画像は Dataset の中で1枚ずつ作り、全画像をメモリに置かない。
画素の比較用に、28×28 に縮小した画像も保存する（画素そのものを特徴量にした比較対象）。

使い方: python step2_extract.py [method ...]   （省略時は none nearest linear）
出力  : work/features_<method>.npz
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import RESULT_DIR, WORK_DIR, SynthConfig, build_operator, render_uint8

REPO_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_DIR / "scripts"))
from load_dinov2 import load_dinov2  # noqa: E402

BATCH_SIZE = 32
SMALL_IMAGE_SIZE = 28
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


class SyntheticWaferDataset(Dataset):
    def __init__(self, meas_x: np.ndarray, meas_y: np.ndarray, op, norm: dict, valid_min: float):
        self.meas_x, self.meas_y, self.op, self.norm, self.valid_min = meas_x, meas_y, op, norm, valid_min

    def __len__(self) -> int:
        return len(self.meas_x)

    def __getitem__(self, index: int) -> dict:
        image = render_uint8(self.op, self.meas_x[index], self.meas_y[index], self.norm, self.valid_min)
        tensor = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)
        small = torch.nn.functional.adaptive_avg_pool2d(tensor[None], SMALL_IMAGE_SIZE)[0]
        return {"image": (tensor - IMAGENET_MEAN) / IMAGENET_STD, "small": small}


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract(method: str, model: torch.nn.Module, device: torch.device, config: SynthConfig) -> None:
    data = np.load(WORK_DIR / "synthetic.npz")
    norm = json.loads((RESULT_DIR / "normalization_params.json").read_text())
    op = build_operator(data["points"], config.image_size, config.wafer_radius_mm, method)
    loader = DataLoader(SyntheticWaferDataset(data["meas_x"], data["meas_y"], op, norm, config.valid_pixel_min),
                        batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    outputs = {"cls": [], "register_mean": [], "patch_mean": [], "small_image": []}
    started = time.time()
    with torch.inference_mode():
        for step, batch in enumerate(loader):
            result = model.forward_features(batch["image"].to(device))
            outputs["cls"].append(result["x_norm_clstoken"].float().cpu().numpy())
            outputs["register_mean"].append(result["x_norm_regtokens"].float().mean(dim=1).cpu().numpy())
            outputs["patch_mean"].append(result["x_norm_patchtokens"].float().mean(dim=1).cpu().numpy())
            outputs["small_image"].append((batch["small"].numpy() * 255).round().astype(np.uint8))
            if step % 50 == 0:
                print(f"  {method}: {min((step + 1) * BATCH_SIZE, len(loader.dataset))}/{len(loader.dataset)} "
                      f"({time.time() - started:.0f}s)", flush=True)
    arrays = {name: np.concatenate(values) for name, values in outputs.items()}
    np.savez_compressed(WORK_DIR / f"features_{method}.npz", **arrays)
    print(f"{method}: 完了 {time.time() - started:.0f}s / " + ", ".join(f"{k} {v.shape}" for k, v in arrays.items()),
          flush=True)


def main() -> int:
    methods = sys.argv[1:] or ["none", "nearest", "linear"]
    config = SynthConfig()
    torch.manual_seed(config.seed)
    device = select_device()
    model = load_dinov2("cpu")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model = model.to(device).eval()
    print("デバイス:", device, flush=True)
    for method in methods:
        extract(method, model, device, config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
