"""DINOv2-S/14-reg を読み込む関数。Notebook から import して使う。

持ち込んだ一式（offline_bundle/）があればネットを使わずに読み込み、
なければ torch.hub で GitHub から取得する。
一式の場所は環境変数 DINOV2_BUNDLE_DIR で変えられる。
"""
import os
from pathlib import Path

import torch

MODEL_NAME = "dinov2_vits14_reg"
WEIGHT_FILE_NAME = "dinov2_vits14_reg4_pretrain.pth"
DEFAULT_BUNDLE_DIR = Path(__file__).resolve().parent.parent / "offline_bundle"
ONLINE_REPO = "facebookresearch/dinov2"


def find_bundle_dir() -> Path | None:
    bundle_dir = Path(os.environ.get("DINOV2_BUNDLE_DIR", DEFAULT_BUNDLE_DIR))
    has_code = (bundle_dir / "dinov2" / "hubconf.py").is_file()
    has_weight = (bundle_dir / WEIGHT_FILE_NAME).is_file()
    return bundle_dir if has_code and has_weight else None


def load_dinov2(device: str = "cpu") -> torch.nn.Module:
    bundle_dir = find_bundle_dir()
    if bundle_dir is not None:
        # source="local" はネットに一切つながらない。重みは別に読み込む
        model = torch.hub.load(str(bundle_dir / "dinov2"), MODEL_NAME,
                               source="local", pretrained=False)
        state_dict = torch.load(bundle_dir / WEIGHT_FILE_NAME,
                                map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        print(f"持ち込んだ一式から読み込みました: {bundle_dir}")
    else:
        model = torch.hub.load(ONLINE_REPO, MODEL_NAME, trust_repo=True)
        print("torch.hub（GitHub）から読み込みました")
    return model.to(device).eval()


if __name__ == "__main__":
    loaded = load_dinov2()
    with torch.no_grad():
        features = loaded(torch.zeros(1, 3, 224, 224))
    print(f"特徴量の形: {tuple(features.shape)}")
