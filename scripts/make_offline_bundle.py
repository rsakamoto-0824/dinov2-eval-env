"""社内へ持ち込むための DINOv2 一式（コードと重み）を、ネットにつながる端末で作る。

作られるもの（offline_bundle/ の中）:
  dinov2/                              … facebookresearch/dinov2 の固定版コード（hubconf.py を含む）
  dinov2_vits14_reg4_pretrain.pth      … DINOv2-S/14-reg の重み
  SHA256SUMS.txt                       … 持ち込み後に壊れていないか確かめるための値
標準ライブラリだけで動くので、Windows でも Mac でもそのまま実行できる。
"""
import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

# 再現性のためコードの版を固定する（2026-12-10 時点の main。動作確認済み）
DINOV2_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
CODE_URL = f"https://github.com/facebookresearch/dinov2/archive/{DINOV2_COMMIT}.zip"
WEIGHT_FILE_NAME = "dinov2_vits14_reg4_pretrain.pth"
WEIGHT_URL = f"https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/{WEIGHT_FILE_NAME}"
WEIGHT_SHA256 = "f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb"
BUNDLE_DIR = Path(__file__).resolve().parent.parent / "offline_bundle"
DOWNLOAD_TIMEOUT_SEC = 300


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_code(target_dir: Path) -> None:
    print(f"コードを取得中: {CODE_URL}")
    with urllib.request.urlopen(CODE_URL, timeout=DOWNLOAD_TIMEOUT_SEC) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    extract_root = target_dir.parent / "_extract"
    shutil.rmtree(extract_root, ignore_errors=True)
    archive.extractall(extract_root)
    # zip の中は "dinov2-<commit>/" という1つのフォルダになっている
    (top_folder,) = list(extract_root.iterdir())
    shutil.rmtree(target_dir, ignore_errors=True)
    top_folder.rename(target_dir)
    extract_root.rmdir()
    (target_dir / "COMMIT.txt").write_text(DINOV2_COMMIT + "\n", encoding="utf-8")


def download_weight(target_path: Path) -> None:
    if target_path.exists() and sha256_of(target_path) == WEIGHT_SHA256:
        print("重みは取得済みです")
        return
    print(f"重みを取得中（約84MB）: {WEIGHT_URL}")
    urllib.request.urlretrieve(WEIGHT_URL, target_path)
    actual = sha256_of(target_path)
    if actual != WEIGHT_SHA256:
        raise RuntimeError(f"重みの SHA256 が一致しません: {actual}")


def main() -> int:
    BUNDLE_DIR.mkdir(exist_ok=True)
    code_dir = BUNDLE_DIR / "dinov2"
    weight_path = BUNDLE_DIR / WEIGHT_FILE_NAME
    download_code(code_dir)
    download_weight(weight_path)
    (BUNDLE_DIR / "SHA256SUMS.txt").write_text(
        f"{WEIGHT_SHA256}  {WEIGHT_FILE_NAME}\n", encoding="utf-8")
    print(f"完成: {BUNDLE_DIR}")
    print("このフォルダごと社内端末へ持ち込んでください")
    return 0


if __name__ == "__main__":
    sys.exit(main())
