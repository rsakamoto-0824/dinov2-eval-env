"""Overlay計測データ → DINOv2特徴量 Notebook の生成スクリプト。

Notebook（.ipynb）は JSON で差分が読みにくいため、このスクリプトを正本とする。
内容を変えるときはこのファイルを編集し、次で作り直す。

    .venv/bin/python tools/build_overlay_notebook.py

出力: notebooks/overlay_wafer_dinov2_features.ipynb（実行結果なし）
"""
from pathlib import Path

import nbformat

NOTEBOOK_PATH = Path(__file__).resolve().parent.parent / "notebooks" / "overlay_wafer_dinov2_features.ipynb"
KERNEL_NAME = "dinov2-eval"
KERNEL_DISPLAY_NAME = "Python 3.14.8 (DINOv2評価)"

cells: list = []


def md(text: str) -> None:
    cells.append(nbformat.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbformat.v4.new_code_cell(text.strip("\n")))


# =============================================================================
md(r"""
# Overlay計測データ → Wafer Map画像 → DINOv2-S/14-reg 特徴量抽出

RawDataシートにある Wafer・Shot・Mark 単位の Overlay 計測値（縦持ち）を Wafer ごとの Map 画像に変え、
**DINOv2-S/14-reg を学習させずに固定の特徴抽出器として使って** Wafer 単位の特徴量を取り出します。

| 節 | 内容 |
|---|---|
| 0 | 必要ライブラリの確認（足りないものだけ導入） |
| 1 | ライブラリのインポートと設定（CONFIG） |
| 2 | Excelデータの読み込み（必要な列だけ、元ファイルは変更しない） |
| 3 | データ品質および構造の確認（有効判定ルールの推定を含む） |
| 4 | 有効測定点の抽出 |
| 5 | Wafer上の絶対Mark座標の計算 |
| 6 | Wafer Mapの画像化（RGB画像と測定点マスク） |
| 7 | DINOv2-S/14-regによる特徴抽出 |
| 8 | 特徴量とメタデータの保存 |
| 9 | 抽出結果の可視化と妥当性確認（Type差・計測レイアウトの影響） |
| 10 | PCAおよびUMAPによる次元圧縮 |
| 11 | k-means・DBSCAN・HDBSCANによるクラスタリング |
| 12 | 最終確認（件数・assert・代表Waferの図） |

> **重要：RGB の各チャネルは自然画像の「赤・緑・青」ではありません。**
> 初期設定では R = measX、G = measY、B = √(measX²+measY²) という**物理量**を入れています。
> DINOv2 は自然画像で事前学習されたモデルなので、ここで得る特徴量は「Map の模様（空間パターン）」を表す汎用的な特徴として使い、
> 個々の次元に物理的な意味があるとは考えないでください。

## 要確認事項（推測で固定せず、設定で切り替えられるようにしたもの）

実データを見てから決めるべき点です。該当する設定名を CONFIG（第1節）で変えられます。

1. **有効判定ルール**：初期値は `StsX == 0 かつ StsY == 0`（`VALID_STATUS_VALUES`、`STATUS_COMBINE`）。第3節でステータスごとの計測値の分布から推定結果を表示するので、実データで確認してください。
2. **Wafer のまとめ方（グループキー）**：初期値は `Type, Wafer, Operation, EqpId, DateTime`（`GROUP_KEYS`）。同じ Wafer ID が複数の工程・日時で出る場合の扱いを確認してください。
3. **追加列**：`LotId`、`Exp1_EqpId`、`Exp2_EqpId` などは、存在すれば読み込んで特徴量テーブルに残します（`OPTIONAL_METADATA_COLUMNS`）。
4. **座標と計測値の単位**：座標は mm、計測値は nm を想定。第3節で値の範囲を表示します。Target_PosX/Y が µm で入っている場合は `TARGET_POS_SCALE_TO_MM` を変えてください。
5. **Wafer 半径**：初期値 150 mm（`WAFFER_RADIUS_MM`。名前は依頼どおりの綴り）。半径 150 mm 以上の測定点は除外します（`EXCLUDE_POINTS_OUTSIDE_WAFER`）。
6. **重複行**：同じ Wafer・同じ Mark 座標の行が複数ある場合、有効な値を平均します（`DUPLICATE_POLICY`）。
7. **補間方法と補間範囲**：初期値は linear（補間できない所は nearest で補完）、範囲は測定点の凸包の中だけ（`INTERPOLATION_METHOD`、`INTERPOLATION_REGION`、`NEIGHBOR_RADIUS_MM`）。
8. **正規化**：全有効点の 1・99 パーセンタイルで切り詰めて 0～1 に変換（`NORMALIZATION_PERCENTILES`）。将来は学習用 Wafer だけで求められます（`NORMALIZATION_FIT_FILTER`）。
9. **未計測と値 0 の区別**：有効な値は `VALID_PIXEL_MIN`（初期 0.05）～1 に、未計測・Wafer 外は 0 にします。
10. **デバイスの選び方**：依頼文は「CPU、CUDA、Apple MPS の順」でしたが、CPU を最初に調べると常に CPU になるため、初期値は **CUDA → MPS → CPU の順で使えるものを選ぶ**（`DEVICE_PREFERENCE="auto"`）にしました。結果を完全に再現したい場合は `"cpu"` を指定してください。
11. **代表特徴量**：初期値は CLS token（`FEATURE_MODE`）。
12. **計測点が少ない Wafer**：有効点が `MIN_VALID_POINTS_PER_WAFER` 未満の Wafer は画像化できないため除外し、一覧を表示します。
""")

# =============================================================================
md(r"""
## 0. 必要ライブラリの確認

足りないライブラリだけを表示します。**毎回の再インストールはしません。**
実際に導入するのは `INSTALL_MISSING = True` にしたときだけです。
社内端末では torch などを管理者がシステム側へ導入済みなので、通常はこのセルで何も導入されません。
""")
code(r"""
# 必要なライブラリ: 「import名」: 「pip install で指定する名前」
# torch・torchvision・umap-learn は元端末の管理者導入版（requirements-admin.txt）に合わせて版を固定
# 手動で入れる場合の例:
#   %pip install pandas numpy openpyxl matplotlib seaborn scipy scikit-learn tqdm pyarrow pillow
#   %pip install torch==2.9.0 torchvision==0.24.0 umap-learn==0.6.0
import importlib.util
import subprocess
import sys

INSTALL_MISSING = False  # True にすると足りないものだけを pip で導入する

REQUIRED_PACKAGES = {
    "pandas": "pandas", "numpy": "numpy", "openpyxl": "openpyxl", "matplotlib": "matplotlib",
    "seaborn": "seaborn", "scipy": "scipy", "sklearn": "scikit-learn", "torch": "torch==2.9.0",
    "torchvision": "torchvision==0.24.0", "tqdm": "tqdm", "pyarrow": "pyarrow", "PIL": "pillow",
    "umap": "umap-learn==0.6.0",
}
missing_packages = [pip_name for module_name, pip_name in REQUIRED_PACKAGES.items()
                    if importlib.util.find_spec(module_name) is None]
if not missing_packages:
    print("必要なライブラリはすべて導入済みです")
elif INSTALL_MISSING:
    print("導入します:", missing_packages)
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing_packages])
else:
    print("足りないライブラリ:", missing_packages)
    print("導入する場合は INSTALL_MISSING = True にして再実行するか、次を実行してください:")
    print(f'"{sys.executable}" -m pip install ' + " ".join(missing_packages))
""")

# =============================================================================
md(r"""
## 1. ライブラリのインポートと設定

設定はすべて `Config` にまとめています。値を変えるときは下の `CONFIG = Config(...)` に引数を渡すか、
作成後に `CONFIG.FEATURE_MODE = "patch_mean"` のように書き換えてから以降のセルを実行してください。

入力ファイルの場所は `EXCEL_PATH`。環境変数 `OVERLAY_EXCEL_PATH` があればそちらを優先します。
相対パスはこの Notebook のあるフォルダが基準です。
""")
code(r"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from openpyxl import load_workbook
from PIL import Image
from scipy.interpolate import RBFInterpolator, griddata
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.stats import spearmanr
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

try:
    import umap  # umap-learn
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)
plt.rcParams["figure.dpi"] = 100
# 日本語の図タイトル用（見つかったフォントを使う。なければ英数字のみ正しく表示される）
for font_name in ["Yu Gothic", "Meiryo", "Hiragino Sans", "BIZ UDGothic", "Noto Sans CJK JP", "IPAexGothic"]:
    if any(font_name == f.name for f in __import__("matplotlib").font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = font_name
        break
plt.rcParams["axes.unicode_minus"] = False

print("Python", sys.version.split()[0], "| torch", torch.__version__, "| pandas", pd.__version__,
      "| numpy", np.__version__, "| UMAP利用可:", UMAP_AVAILABLE)
""")
code(r"""
NOTEBOOK_DIR = Path.cwd()

# チャネル定義: 名前 → (使う列, 有効判定に使う成分)。新しいチャネルはここに足す
CHANNEL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "measX": {"value_column": "measX", "valid_components": ("x",), "description": "Overlay X 計測値 [nm]"},
    "measY": {"value_column": "measY", "valid_components": ("y",), "description": "Overlay Y 計測値 [nm]"},
    "magnitude": {"value_column": "magnitude", "valid_components": ("x", "y"),
                  "description": "sqrt(measX^2 + measY^2) [nm]"},
}


@dataclass
class Config:
    # ---- 入出力 ----
    EXCEL_PATH: Path = Path(os.environ.get("OVERLAY_EXCEL_PATH", "data/overlay_rawdata.xlsx"))
    SHEET_NAME: str = "RawData"
    OUTPUT_DIR: Path = Path("output")
    # ---- 列 ----
    REQUIRED_COLUMNS: tuple[str, ...] = (
        "Type", "Wafer", "Operation", "EqpId", "DateTime", "ShotNo", "Field_PosX", "Field_PosY",
        "Field_PosR", "Direction", "MarkNo", "Target_PosX", "Target_PosY", "measX", "measY", "StsX", "StsY")
    # 存在すれば読み込み、特徴量テーブルへ残す列（今後追加される可能性のある列）
    OPTIONAL_METADATA_COLUMNS: tuple[str, ...] = ("LotId", "Exp1_EqpId", "Exp2_EqpId")
    # 1 Wafer をまとめるキー（同じ Wafer ID が複数工程に出る場合はここを変える）
    GROUP_KEYS: tuple[str, ...] = ("Type", "Wafer", "Operation", "EqpId", "DateTime")
    # ---- 有効判定 ----
    VALID_STATUS_VALUES: dict[str, tuple[Any, ...]] = field(
        default_factory=lambda: {"StsX": (0,), "StsY": (0,)})
    STATUS_COMBINE: str = "all"  # "all": StsX・StsY がともに有効な行だけ / "any": 片方でも有効なら成分ごとに使う
    # ---- 座標 ----
    WAFFER_RADIUS_MM: float = 150.0   # Wafer 外周の半径（依頼どおりの名前）
    EXCLUDE_POINTS_OUTSIDE_WAFER: bool = True  # 半径 >= WAFFER_RADIUS_MM の点を除外
    TARGET_POS_SCALE_TO_MM: float = 1.0  # Target_PosX/Y が µm なら 0.001
    FIELD_POSR_TOLERANCE_MM: float = 0.01  # Field_PosR と sqrt(X^2+Y^2) の差の許容値
    DUPLICATE_POLICY: str = "mean"  # 同じ Wafer・同じ Mark 座標の重複点: "mean" / "first"
    # ---- 画像 ----
    IMAGE_SIZE: int = 224  # 14 の倍数
    PATCH_SIZE: int = 14   # DINOv2-S/14 の patch size
    CHANNELS: tuple[str, str, str] = ("measX", "measY", "magnitude")  # R, G, B
    INTERPOLATION_METHOD: str = "linear"  # "none" / "nearest" / "linear" / "rbf"
    LINEAR_FALLBACK_NEAREST: bool = True  # linear で値が出ない画素を nearest で補う
    INTERPOLATION_REGION: str = "convex_hull"  # "convex_hull" / "neighborhood" / "convex_hull_and_neighborhood"
    NEIGHBOR_RADIUS_MM: float | None = None  # None なら点の間隔の中央値 × NEIGHBOR_RADIUS_FACTOR
    NEIGHBOR_RADIUS_FACTOR: float = 1.5
    RBF_KERNEL: str = "thin_plate_spline"
    RBF_NEIGHBORS: int = 50
    RBF_SMOOTHING: float = 0.0
    MIN_VALID_POINTS_PER_WAFER: int = 3
    # ---- 正規化 ----
    NORMALIZATION_PERCENTILES: tuple[float, float] = (1.0, 99.0)
    NORMALIZATION_FIT_FILTER: dict[str, list[Any]] | None = None  # 例 {"Wafer": [...]} で学習用だけから計算
    VALID_PIXEL_MIN: float = 0.05  # 有効な値は [VALID_PIXEL_MIN, 1]、未計測・Wafer外は 0
    # ---- DINOv2 ----
    MODEL_NAME: str = "dinov2_vits14_reg"
    DEVICE_PREFERENCE: str = "auto"  # "auto"(CUDA→MPS→CPU) / "cpu" / "cuda" / "mps"
    BATCH_SIZE: int = 16
    NUM_WORKERS: int = 0  # Windows の Jupyter では 0 が安全
    IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
    IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
    TOKEN_KEYS: dict[str, str] = field(default_factory=lambda: {
        "cls": "x_norm_clstoken", "register": "x_norm_regtokens", "patch": "x_norm_patchtokens"})
    FEATURE_MODE: str = "cls"  # "cls" / "patch_mean" / "cls_patch_mean_concat"
    SAVE_PATCH_TOKENS: bool = True  # Wafer ごとの patch token を .npy で保存
    LAYOUT_CHECK_WITH_MASK_FEATURES: bool = True  # マスク画像の特徴量も出してレイアウトの影響を確認
    # ---- 次元圧縮・クラスタリング ----
    SEED: int = 42
    STANDARDIZE_FEATURES: bool = True
    TYPE_CENTERING: bool = False  # True で Type ごとの平均を引いてから圧縮（Type 差を除いた比較）
    PCA_MAX_COMPONENTS: int = 50
    CLUSTER_PCA_COMPONENTS: int = 10
    UMAP_N_NEIGHBORS: int = 15
    UMAP_MIN_DIST: float = 0.1
    KMEANS_N_CLUSTERS: int | None = None  # None ならシルエット係数で 2～KMEANS_MAX_CLUSTERS から選ぶ
    KMEANS_MAX_CLUSTERS: int = 8
    DBSCAN_EPS: float | None = None  # None なら k距離の DBSCAN_EPS_QUANTILE 分位点
    DBSCAN_MIN_SAMPLES: int = 4
    DBSCAN_EPS_QUANTILE: float = 0.9
    HDBSCAN_BACKEND: str = "sklearn"  # "sklearn" / "hdbscan"
    HDBSCAN_MIN_CLUSTER_SIZE: int = 3
    # ---- 表示 ----
    EXAMPLES_PER_TYPE: int = 2
    REPRESENTATIVE_WAFER_INDEX: int = 0  # 代表 Wafer（wafer_table の行番号）


CONFIG = Config()


def resolve_path(path: Path) -> Path:
    # 相対パスは Notebook のフォルダ基準にする（Windows でも同じ書き方で動くよう pathlib を使う）
    return path if path.is_absolute() else (NOTEBOOK_DIR / path).resolve()


def validate_config(config: Config) -> None:
    errors = []
    if config.IMAGE_SIZE % config.PATCH_SIZE != 0:
        errors.append(f"IMAGE_SIZE={config.IMAGE_SIZE} は PATCH_SIZE={config.PATCH_SIZE} の倍数にしてください")
    if config.INTERPOLATION_METHOD not in {"none", "nearest", "linear", "rbf"}:
        errors.append(f"INTERPOLATION_METHOD が不正です: {config.INTERPOLATION_METHOD}")
    if config.INTERPOLATION_REGION not in {"convex_hull", "neighborhood", "convex_hull_and_neighborhood"}:
        errors.append(f"INTERPOLATION_REGION が不正です: {config.INTERPOLATION_REGION}")
    if config.FEATURE_MODE not in {"cls", "patch_mean", "cls_patch_mean_concat"}:
        errors.append(f"FEATURE_MODE が不正です: {config.FEATURE_MODE}")
    if config.STATUS_COMBINE not in {"all", "any"}:
        errors.append(f"STATUS_COMBINE は 'all' か 'any': {config.STATUS_COMBINE}")
    if len(config.CHANNELS) != 3 or any(c not in CHANNEL_DEFINITIONS for c in config.CHANNELS):
        errors.append(f"CHANNELS は CHANNEL_DEFINITIONS の名前を3つ: {config.CHANNELS}")
    if not 0 <= config.VALID_PIXEL_MIN < 1:
        errors.append("VALID_PIXEL_MIN は 0 以上 1 未満にしてください")
    low, high = config.NORMALIZATION_PERCENTILES
    if not 0 <= low < high <= 100:
        errors.append(f"NORMALIZATION_PERCENTILES が不正です: {config.NORMALIZATION_PERCENTILES}")
    if config.WAFFER_RADIUS_MM <= 0:
        errors.append("WAFFER_RADIUS_MM は正の値にしてください")
    if errors:
        raise ValueError("設定エラー:\n- " + "\n- ".join(errors))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # 同じ入力から同じ結果を出すため、決定的な演算を優先する（未対応の演算は警告のみ）
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


validate_config(CONFIG)
set_seed(CONFIG.SEED)
EXCEL_PATH = resolve_path(CONFIG.EXCEL_PATH)
OUTPUT_DIR = resolve_path(CONFIG.OUTPUT_DIR)
IMAGE_DIR, MASK_DIR, FIGURE_DIR = OUTPUT_DIR / "wafer_images", OUTPUT_DIR / "wafer_masks", OUTPUT_DIR / "figures"
PATCH_TOKEN_DIR = OUTPUT_DIR / "patch_tokens"
for directory in (OUTPUT_DIR, IMAGE_DIR, MASK_DIR, FIGURE_DIR, PATCH_TOKEN_DIR):
    directory.mkdir(parents=True, exist_ok=True)
print("入力:", EXCEL_PATH)
print("出力:", OUTPUT_DIR)


def save_figure(fig: plt.Figure, name: str) -> Path:
    path = FIGURE_DIR / f"{name}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    return path
""")

# =============================================================================
md(r"""
## 2. Excelデータの読み込み

- 最初にシート名と見出し行だけを読み、必要な列がそろっているかを確認します。
- 次に**必要な列だけ**を読み込みます（`REQUIRED_COLUMNS` ＋ 存在する `OPTIONAL_METADATA_COLUMNS`）。
- 元のExcelファイルは読み取り専用で開き、**変更しません**。読み込み前後でファイルのハッシュ値が同じことを最後に確認します。
""")
code(r"""
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_header(path: Path, sheet_name: str) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Excelファイルが見つかりません: {path}\n"
            "CONFIG.EXCEL_PATH か環境変数 OVERLAY_EXCEL_PATH で場所を指定してください。")
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet_name not in workbook.sheetnames:
            raise ValueError(f"シート '{sheet_name}' がありません。存在するシート: {workbook.sheetnames}")
        header = next(workbook[sheet_name].iter_rows(min_row=1, max_row=1, values_only=True), None)
    finally:
        workbook.close()
    if header is None:
        raise ValueError(f"シート '{sheet_name}' が空です")
    return [str(name).strip() for name in header if name is not None]


def load_rawdata(path: Path, config: Config) -> tuple[pd.DataFrame, list[str]]:
    header = read_header(path, config.SHEET_NAME)
    missing = [c for c in config.REQUIRED_COLUMNS if c not in header]
    missing_keys = [c for c in config.GROUP_KEYS if c not in header]
    if missing or missing_keys:
        raise ValueError(f"必要な列がありません: {sorted(set(missing + missing_keys))}\nシートの列: {header}")
    optional_found = [c for c in config.OPTIONAL_METADATA_COLUMNS if c in header]
    use_columns = list(dict.fromkeys([*config.REQUIRED_COLUMNS, *config.GROUP_KEYS, *optional_found]))
    frame = pd.read_excel(path, sheet_name=config.SHEET_NAME, usecols=lambda c: str(c).strip() in use_columns,
                          engine="openpyxl")
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame, header


EXCEL_SHA256_BEFORE = file_sha256(EXCEL_PATH)
raw_df, excel_header = load_rawdata(EXCEL_PATH, CONFIG)
TOTAL_ROWS_READ = len(raw_df)
print("シートの全列:", excel_header)
print("読み込んだ列:", list(raw_df.columns))
print("raw_df.shape:", raw_df.shape)
raw_df.head()
""")

# =============================================================================
md(r"""
## 3. データ品質および構造の確認

処理の前に、実データの中身を確認します。

1. 列名・データ型・欠損数・ユニーク数
2. 数値の範囲（座標の単位、計測値の大きさ）
3. Wafer数・Type数・WaferごとのShot数・ShotごとのMark数
4. StsX / StsY の値と、ステータスごとの計測値（**有効判定ルールの推定**）
5. Field_PosR と √(Field_PosX²+Field_PosY²) の整合、重複行

ここでは型の変換（数値・日時）も行います。
""")
code(r"""
NUMERIC_COLUMNS = ["ShotNo", "Field_PosX", "Field_PosY", "Field_PosR", "MarkNo", "Target_PosX", "Target_PosY",
                   "measX", "measY", "StsX", "StsY"]


def convert_types(frame: pd.DataFrame) -> pd.DataFrame:
    converted = frame.copy()
    for column in NUMERIC_COLUMNS:
        before_missing = converted[column].isna().sum()
        converted[column] = pd.to_numeric(converted[column], errors="coerce")
        newly_missing = converted[column].isna().sum() - before_missing
        if newly_missing:
            print(f"注意: {column} に数値へ変換できない値が {newly_missing} 件あり、欠損にしました")
    before_missing = converted["DateTime"].isna().sum()
    converted["DateTime"] = pd.to_datetime(converted["DateTime"], errors="coerce")
    if converted["DateTime"].isna().sum() > before_missing:
        print("注意: DateTime に日時へ変換できない値があり、欠損にしました")
    return converted


def column_profile(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "dtype": frame.dtypes.astype(str),
        "欠損数": frame.isna().sum(),
        "欠損率[%]": (frame.isna().mean() * 100).round(3),
        "ユニーク数": frame.nunique(dropna=True),
        "例": [frame[c].dropna().iloc[0] if frame[c].notna().any() else None for c in frame.columns],
    })


print("型変換前の dtype:")
print(raw_df.dtypes.to_string())
data_df = convert_types(raw_df)
print("\ndata_df.shape:", data_df.shape)
column_profile(data_df)
""")
code(r"""
# 数値列の範囲（座標が mm、計測値が nm として妥当な大きさかを確認する）
data_df[NUMERIC_COLUMNS].describe(percentiles=[0.01, 0.5, 0.99]).T
""")
code(r"""
def structure_summary(frame: pd.DataFrame, group_keys: list[str]) -> dict[str, pd.DataFrame | int]:
    wafer_groups = frame.groupby(group_keys, dropna=False)
    shots_per_wafer = wafer_groups["ShotNo"].nunique().rename("shot_count").reset_index()
    marks_per_shot = (frame.groupby([*group_keys, "ShotNo"], dropna=False)["MarkNo"].nunique()
                      .rename("mark_count").reset_index())
    return {
        "wafer_count": wafer_groups.ngroups,
        "unique_wafer_ids": frame["Wafer"].nunique(),
        "type_count": frame["Type"].nunique(),
        "shots_per_wafer": shots_per_wafer,
        "marks_per_shot": marks_per_shot,
    }


GROUP_KEYS = list(CONFIG.GROUP_KEYS)
structure = structure_summary(data_df, GROUP_KEYS)
print(f"Wafer数（グループキー {GROUP_KEYS} の組数）: {structure['wafer_count']}")
print(f"Wafer ID のユニーク数: {structure['unique_wafer_ids']}")
print(f"Type数: {structure['type_count']}")
print("\nType別 Wafer数:")
print(data_df.groupby("Type")[GROUP_KEYS].apply(lambda g: len(g.drop_duplicates())).to_string())
print("\nType別 WaferごとのShot数:")
display(structure["shots_per_wafer"].groupby("Type")["shot_count"].describe())
print("Type別 ShotごとのMark数:")
display(structure["marks_per_shot"].groupby("Type")["mark_count"].describe())
print("ShotごとのMark数の度数:")
display(structure["marks_per_shot"].groupby(["Type", "mark_count"]).size().unstack(fill_value=0))

# 同じ Wafer ID が複数のグループ（工程・日時など）に出ていないか
groups_per_wafer_id = data_df[GROUP_KEYS].drop_duplicates().groupby("Wafer").size()
multi = groups_per_wafer_id[groups_per_wafer_id > 1]
print(f"複数グループに出る Wafer ID: {len(multi)} 件", list(multi.index[:10]))
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(data=structure["shots_per_wafer"], x="shot_count", hue="Type", multiple="dodge", ax=axes[0])
axes[0].set_title("Wafer ごとの Shot 数（Type 別）")
sns.countplot(data=structure["marks_per_shot"], x="mark_count", hue="Type", ax=axes[1])
axes[1].set_title("Shot ごとの Mark 数（Type 別）")
fig.tight_layout()
save_figure(fig, "03_shot_mark_counts")
plt.show()
""")
md(r"""
### 3-1. StsX / StsY と有効判定ルールの推定

ステータスの値ごとに、計測値がちょうど 0 の割合や欠損の割合を見ます。
「計測値がほぼ 0 か欠損ばかりのステータス」は、**未測定・無効を表す値**である可能性が高いと判断します。
ここでの推定は参考表示で、実際の判定は CONFIG の `VALID_STATUS_VALUES` で決まります。
""")
code(r"""
def status_profile(frame: pd.DataFrame, status_column: str, value_column: str) -> pd.DataFrame:
    grouped = frame.groupby(status_column, dropna=False)[value_column]
    return pd.DataFrame({
        "行数": grouped.size(),
        "値が0の割合": grouped.apply(lambda s: float((s == 0).mean())).round(3),
        "欠損の割合": grouped.apply(lambda s: float(s.isna().mean())).round(3),
        "絶対値の中央値": grouped.apply(lambda s: float(s.abs().median()) if s.notna().any() else np.nan),
    })


def estimate_valid_status(profile: pd.DataFrame, suspicious_share: float = 0.5) -> list[Any]:
    # 値が0・欠損の割合が高くないステータスを「有効らしい」と推定する
    looks_valid = profile[(profile["値が0の割合"] + profile["欠損の割合"]) < suspicious_share]
    return list(looks_valid.index)


estimated_rules = {}
for status_column, value_column in (("StsX", "measX"), ("StsY", "measY")):
    profile = status_profile(data_df, status_column, value_column)
    estimated_rules[status_column] = estimate_valid_status(profile)
    print(f"--- {status_column}（{value_column}）---")
    display(profile)
print("StsX × StsY の組み合わせ:")
display(pd.crosstab(data_df["StsX"], data_df["StsY"], dropna=False))
print("推定された『有効らしい』ステータス値:", estimated_rules)
print("実際に使う設定 VALID_STATUS_VALUES:", CONFIG.VALID_STATUS_VALUES, "/ STATUS_COMBINE:", CONFIG.STATUS_COMBINE)
for column, values in estimated_rules.items():
    if set(values) != set(CONFIG.VALID_STATUS_VALUES[column]):
        print(f"注意: {column} の推定 {values} と設定 {CONFIG.VALID_STATUS_VALUES[column]} が違います。要確認です。")
""")
code(r"""
# Field_PosR と sqrt(Field_PosX^2 + Field_PosY^2) の整合
computed_radius = np.hypot(data_df["Field_PosX"], data_df["Field_PosY"])
radius_gap = (data_df["Field_PosR"] - computed_radius).abs()
print(f"Field_PosR の差: 最大 {radius_gap.max():.4f} mm、許容値 {CONFIG.FIELD_POSR_TOLERANCE_MM} mm を超える行 "
      f"{int((radius_gap > CONFIG.FIELD_POSR_TOLERANCE_MM).sum())} 件")

# 同じ Wafer・Shot・Mark の重複行
duplicate_keys = [*GROUP_KEYS, "ShotNo", "MarkNo"]
duplicate_rows = data_df.duplicated(subset=duplicate_keys, keep=False)
print(f"同じ {duplicate_keys} を持つ重複行: {int(duplicate_rows.sum())} 行")
if duplicate_rows.any():
    display(data_df[duplicate_rows].sort_values(duplicate_keys).head(10))
""")

# =============================================================================
md(r"""
## 4. 有効測定点の抽出

- `VALID_STATUS_VALUES` に含まれるステータスを有効とします（初期値：StsX == 0、StsY == 0）。
- `STATUS_COMBINE="all"` では StsX・StsY がともに有効な行だけを有効測定点にします。
- 無効な成分の計測値は、0 が入っていても **NaN（欠測）** に置き換えます。0 埋めされた値を有効な 0 として使わないためです。
- 計測値そのものが欠損している成分も無効にします。
""")
code(r"""
def apply_validity(frame: pd.DataFrame, config: Config) -> pd.DataFrame:
    result = frame.copy()
    x_ok = result["StsX"].isin(config.VALID_STATUS_VALUES["StsX"]) & result["measX"].notna()
    y_ok = result["StsY"].isin(config.VALID_STATUS_VALUES["StsY"]) & result["measY"].notna()
    if config.STATUS_COMBINE == "all":
        both = x_ok & y_ok
        x_ok, y_ok = both, both
    result["x_valid"] = x_ok
    result["y_valid"] = y_ok
    result["point_valid"] = x_ok | y_ok
    result["measX"] = result["measX"].where(x_ok)  # 無効は NaN（0 として扱わない）
    result["measY"] = result["measY"].where(y_ok)
    result["magnitude"] = np.sqrt(result["measX"] ** 2 + result["measY"] ** 2)  # 片方が NaN なら NaN
    return result


data_df = apply_validity(data_df, CONFIG)
VALID_POINT_COUNT = int(data_df["point_valid"].sum())
INVALID_POINT_COUNT = int((~data_df["point_valid"]).sum())
print(f"有効測定点: {VALID_POINT_COUNT} / 無効測定点: {INVALID_POINT_COUNT} / 合計 {len(data_df)}")
print("成分ごとの有効数: X =", int(data_df["x_valid"].sum()), " Y =", int(data_df["y_valid"].sum()))
print("data_df.shape:", data_df.shape)
""")

# =============================================================================
md(r"""
## 5. Wafer上の絶対Mark座標の計算

$$\text{Mark\_PosX} = \text{Field\_PosX} + \text{Target\_PosX},\qquad \text{Mark\_PosY} = \text{Field\_PosY} + \text{Target\_PosY}$$

- ShotNo・MarkNo は**並び順として使わず**、この実座標だけで Map を作ります。
- 半径 `WAFFER_RADIUS_MM` 以上の点は Wafer 外として除外します（設定で無効化可）。
- 同じ Wafer・同じ Mark 座標の点が複数あれば、有効な値を平均します（`DUPLICATE_POLICY`）。
- Wafer ごとに通し番号 `wafer_uid` を振り、画像ファイル名にも使います。
""")
code(r"""
def add_mark_coordinates(frame: pd.DataFrame, config: Config) -> pd.DataFrame:
    result = frame.copy()
    result["Mark_PosX"] = result["Field_PosX"] + result["Target_PosX"] * config.TARGET_POS_SCALE_TO_MM
    result["Mark_PosY"] = result["Field_PosY"] + result["Target_PosY"] * config.TARGET_POS_SCALE_TO_MM
    result["Mark_PosR"] = np.hypot(result["Mark_PosX"], result["Mark_PosY"])
    coordinate_missing = result[["Mark_PosX", "Mark_PosY"]].isna().any(axis=1)
    if coordinate_missing.any():
        print(f"注意: 座標が欠損している行 {int(coordinate_missing.sum())} 件を無効にします")
    outside = result["Mark_PosR"] >= config.WAFFER_RADIUS_MM
    print(f"半径 {config.WAFFER_RADIUS_MM} mm 以上の行: {int(outside.sum())} 件"
          + ("（除外）" if config.EXCLUDE_POINTS_OUTSIDE_WAFER else "（除外しない設定）"))
    drop = coordinate_missing | (outside if config.EXCLUDE_POINTS_OUTSIDE_WAFER else False)
    for column in ("x_valid", "y_valid", "point_valid"):
        result.loc[drop, column] = False
    result.loc[drop, ["measX", "measY", "magnitude"]] = np.nan
    return result


def build_wafer_table(frame: pd.DataFrame, config: Config) -> pd.DataFrame:
    keys = list(config.GROUP_KEYS)
    grouped = frame.groupby(keys, dropna=False, sort=True)
    table = grouped.agg(
        valid_shot_count=("ShotNo", lambda s: s[frame.loc[s.index, "point_valid"]].nunique()),
        valid_mark_count=("point_valid", "sum"),
        total_mark_count=("point_valid", "size"),
        shot_count=("ShotNo", "nunique"),
    ).reset_index()
    # 追加メタデータ列: 1 Wafer に複数の値があれば ";" でつなぎ、注意を出す
    for column in [c for c in config.OPTIONAL_METADATA_COLUMNS if c in frame.columns and c not in keys]:
        values = grouped[column].agg(lambda s: ";".join(sorted({str(v) for v in s.dropna()})))
        table[column] = values.to_numpy()
        if values.str.contains(";").any():
            print(f"注意: {column} が1つの Wafer 内で複数の値を持つ Wafer があります（';' でつないで保存）")
    table.insert(0, "wafer_uid", [f"W{i:05d}" for i in range(len(table))])
    table["valid_mark_count"] = table["valid_mark_count"].astype(int)
    return table


data_df = add_mark_coordinates(data_df, CONFIG)
wafer_table = build_wafer_table(data_df, CONFIG)
# 各行がどの Wafer に属するかを付ける（グループキーの組で結合）
data_df = data_df.merge(wafer_table[["wafer_uid", *GROUP_KEYS]], on=GROUP_KEYS, how="left", validate="many_to_one")
assert data_df["wafer_uid"].notna().all(), "Wafer の対応付けに失敗した行があります"
INPUT_WAFER_COUNT = len(wafer_table)
FINAL_VALID_POINT_COUNT = int(data_df["point_valid"].sum())  # Wafer外・座標欠損を除いた後
print(f"画像化に使う有効測定点: {FINAL_VALID_POINT_COUNT}（ステータス判定だけの有効点 {VALID_POINT_COUNT}）")
print("data_df.shape:", data_df.shape, "/ wafer_table.shape:", wafer_table.shape)
wafer_table.head()
""")
code(r"""
# Type ごとの Mark 座標（実座標で配置されていることの確認）
types = sorted(data_df["Type"].astype(str).unique())
fig, axes = plt.subplots(1, len(types), figsize=(4.2 * len(types), 4.2), squeeze=False)
for ax, type_name in zip(axes[0], types):
    subset = data_df[data_df["Type"].astype(str) == type_name].drop_duplicates(["Mark_PosX", "Mark_PosY"])
    ax.scatter(subset["Mark_PosX"], subset["Mark_PosY"], s=2, c="tab:blue")
    ax.add_patch(plt.Circle((0, 0), CONFIG.WAFFER_RADIUS_MM, fill=False, color="gray"))
    lim = CONFIG.WAFFER_RADIUS_MM * 1.05
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", title=f"{type_name}（{len(subset)} 座標）",
           xlabel="Mark_PosX [mm]", ylabel="Mark_PosY [mm]")
fig.suptitle("Type ごとの Mark 実座標")
fig.tight_layout()
save_figure(fig, "05_mark_positions_by_type")
plt.show()

valid_points = data_df[data_df["point_valid"]]
print("有効点の座標範囲 [mm]: X", valid_points["Mark_PosX"].min().round(2), "～", valid_points["Mark_PosX"].max().round(2),
      " / Y", valid_points["Mark_PosY"].min().round(2), "～", valid_points["Mark_PosY"].max().round(2),
      " / 最大半径", valid_points["Mark_PosR"].max().round(2))
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.boxplot(data=wafer_table, x="Type", y="valid_shot_count", ax=axes[0])
axes[0].set_title("Type ごとの有効 Shot 数（Wafer単位）")
sns.boxplot(data=wafer_table, x="Type", y="valid_mark_count", ax=axes[1])
axes[1].set_title("Type ごとの有効 Mark 数（Wafer単位）")
type_codes = pd.factorize(wafer_table["Type"])[0]
axes[2].bar(range(len(wafer_table)), wafer_table["valid_mark_count"], color=plt.get_cmap("tab10")(type_codes % 10))
axes[2].set(title="Wafer ごとの有効測定点数", xlabel="wafer_uid の順", ylabel="有効点数")
fig.tight_layout()
save_figure(fig, "05_valid_counts_by_type")
plt.show()
""")

# =============================================================================
md(r"""
## 6. Wafer Mapの画像化

### 座標系（画像配列との違い）
- 物理座標：Wafer 中心が原点、**X は右が正、Y は上が正**（単位 mm）。
- 画像配列：`image[row, col]`。**row（行）は下へ増える**ため、`row = 0` が Y = +R（上端）、`row = H-1` が Y = −R（下端）です。
- 画素 `(row, col)` の中心の物理座標：`x = (col + 0.5) / W × 2R − R`、`y = R − (row + 0.5) / H × 2R`。
- 画像は Wafer 全体（直径 2R）を一辺とする正方形で、Wafer 中心が画像中心になります。

### 値の入れ方
- 各チャネルを Wafer 間で比較できる**共通の正規化**（1・99 パーセンタイルで切り詰め → 0～1）にかけます。Wafer ごとの min-max は使いません。
- 有効な値は `[VALID_PIXEL_MIN, 1]` に入れ、**未計測・Wafer 外は 0** にします。Overlay 値 0 は 0 にならないので、未計測と区別できます。
- 補間は測定点の凸包の中（または近傍）だけで行い、**外挿はしません**。
- 測定点が入る画素を示す**測定点マスク**を別に持ち、PNG でも保存します。
""")
code(r"""
@dataclass
class PixelGrid:
    size: int
    radius_mm: float
    x_mm: np.ndarray        # (H, W) 各画素中心の X
    y_mm: np.ndarray        # (H, W) 各画素中心の Y
    inside_wafer: np.ndarray  # (H, W) bool


def make_pixel_grid(size: int, radius_mm: float) -> PixelGrid:
    centers = (np.arange(size) + 0.5) / size * 2 * radius_mm - radius_mm  # 左→右 / 下→上 の座標
    x_mm = np.tile(centers, (size, 1))                 # 列が増えると X が増える
    y_mm = np.tile(centers[::-1][:, None], (1, size))  # 行が増えると Y が減る（row=0 が上端 +R）
    inside = np.hypot(x_mm, y_mm) < radius_mm
    return PixelGrid(size, radius_mm, x_mm, y_mm, inside)


def to_pixel_index(x_mm: np.ndarray, y_mm: np.ndarray, grid: PixelGrid) -> tuple[np.ndarray, np.ndarray]:
    scale = grid.size / (2 * grid.radius_mm)
    cols = np.clip(np.floor((x_mm + grid.radius_mm) * scale).astype(int), 0, grid.size - 1)
    rows = np.clip(np.floor((grid.radius_mm - y_mm) * scale).astype(int), 0, grid.size - 1)
    return rows, cols


PIXEL_GRID = make_pixel_grid(CONFIG.IMAGE_SIZE, CONFIG.WAFFER_RADIUS_MM)
print("画素グリッド:", PIXEL_GRID.x_mm.shape, f"/ 1画素 = {2 * CONFIG.WAFFER_RADIUS_MM / CONFIG.IMAGE_SIZE:.3f} mm",
      "/ Wafer内の画素数:", int(PIXEL_GRID.inside_wafer.sum()))
print("左上の画素中心:", (PIXEL_GRID.x_mm[0, 0].round(2), PIXEL_GRID.y_mm[0, 0].round(2)),
      " 右下の画素中心:", (PIXEL_GRID.x_mm[-1, -1].round(2), PIXEL_GRID.y_mm[-1, -1].round(2)))
""")
md(r"""
### 6-1. 正規化パラメータ

`fit_normalization()` は、渡された有効点だけから各チャネルのパーセンタイルを求めます。
将来 train / test に分けるときは、**train の行だけを渡して**求めた値を test にも使えば、データリークを避けられます
（`NORMALIZATION_FIT_FILTER` で対象 Wafer を絞れます）。
""")
code(r"""
def select_fit_rows(frame: pd.DataFrame, fit_filter: dict[str, list[Any]] | None) -> pd.DataFrame:
    if not fit_filter:
        return frame
    mask = pd.Series(True, index=frame.index)
    for column, allowed in fit_filter.items():
        if column not in frame.columns:
            raise KeyError(f"NORMALIZATION_FIT_FILTER の列 '{column}' がデータにありません")
        mask &= frame[column].isin(allowed)
    if not mask.any():
        raise ValueError("NORMALIZATION_FIT_FILTER に当てはまる行がありません")
    return frame[mask]


def channel_valid_mask(frame: pd.DataFrame, channel: str) -> pd.Series:
    definition = CHANNEL_DEFINITIONS[channel]
    mask = pd.Series(True, index=frame.index)
    for component in definition["valid_components"]:
        mask &= frame[f"{component}_valid"]
    return mask & frame[definition["value_column"]].notna()


def fit_normalization(frame: pd.DataFrame, channels: list[str], percentiles: tuple[float, float]) -> dict[str, Any]:
    params: dict[str, Any] = {"method": "percentile_clip", "percentiles": list(percentiles), "channels": {}}
    for channel in channels:
        values = frame.loc[channel_valid_mask(frame, channel), CHANNEL_DEFINITIONS[channel]["value_column"]]
        if values.empty:
            raise ValueError(f"チャネル {channel} の有効な値がありません。有効判定の設定を確認してください")
        low, high = np.percentile(values.to_numpy(dtype=float), percentiles)
        params["channels"][channel] = {"low": float(low), "high": float(high), "n_points": int(len(values)),
                                       "description": CHANNEL_DEFINITIONS[channel]["description"]}
    params["fit_wafer_count"] = int(frame["wafer_uid"].nunique())
    return params


def normalize_values(values: np.ndarray, channel_params: dict[str, float]) -> np.ndarray:
    low, high = channel_params["low"], channel_params["high"]
    if high <= low:  # 値がすべて同じ場合は中央に置く
        return np.where(np.isnan(values), np.nan, 0.5)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


fit_rows = select_fit_rows(data_df, CONFIG.NORMALIZATION_FIT_FILTER)
NORMALIZATION_PARAMS = fit_normalization(fit_rows, list(CONFIG.CHANNELS), CONFIG.NORMALIZATION_PERCENTILES)
print(json.dumps(NORMALIZATION_PARAMS, ensure_ascii=False, indent=2))
""")
md(r"""
### 6-2. 補間と画像化の関数

1. Wafer の点をチャネルごとに集める（重複座標は平均）。
2. 補間しない画像（`method="none"`）：測定点が入る画素にだけ値を置く。
3. 補間した画像：補間範囲（凸包・近傍）の中の画素だけを補間。linear で値が出ない画素は nearest で補う。
4. 正規化して `[VALID_PIXEL_MIN, 1]` に入れ、範囲外は 0。
""")
code(r"""
def channel_points(wafer_rows: pd.DataFrame, channel: str, policy: str) -> tuple[np.ndarray, np.ndarray]:
    value_column = CHANNEL_DEFINITIONS[channel]["value_column"]
    rows = wafer_rows.loc[channel_valid_mask(wafer_rows, channel), ["Mark_PosX", "Mark_PosY", value_column]]
    grouped = rows.groupby(["Mark_PosX", "Mark_PosY"], sort=True)[value_column]
    aggregated = grouped.mean() if policy == "mean" else grouped.first()
    points = np.column_stack([aggregated.index.get_level_values(0), aggregated.index.get_level_values(1)])
    return points.astype(float), aggregated.to_numpy(dtype=float)


def neighbor_radius(points: np.ndarray, config: Config) -> float:
    if config.NEIGHBOR_RADIUS_MM is not None:
        return float(config.NEIGHBOR_RADIUS_MM)
    if len(points) < 2:
        return 2 * config.WAFFER_RADIUS_MM / config.IMAGE_SIZE
    distances, _ = cKDTree(points).query(points, k=2)
    return float(np.median(distances[:, 1]) * config.NEIGHBOR_RADIUS_FACTOR)


def interpolation_region(points: np.ndarray, grid: PixelGrid, config: Config) -> np.ndarray:
    targets = np.column_stack([grid.x_mm.ravel(), grid.y_mm.ravel()])
    region = grid.inside_wafer.ravel().copy()
    use_hull = config.INTERPOLATION_REGION in {"convex_hull", "convex_hull_and_neighborhood"}
    use_neighbor = config.INTERPOLATION_REGION in {"neighborhood", "convex_hull_and_neighborhood"}
    if use_hull:
        try:
            region &= Delaunay(points).find_simplex(targets) >= 0
        except (QhullError, ValueError):
            use_neighbor = True  # 点が一直線上などで凸包が作れない → 近傍だけに限定する
    if use_neighbor:
        distances, _ = cKDTree(points).query(targets, k=1)
        region &= distances <= neighbor_radius(points, config)
    return region.reshape(grid.x_mm.shape)


def rasterize_points(points: np.ndarray, values: np.ndarray, grid: PixelGrid) -> np.ndarray:
    # 補間なし: 点が入る画素に値を置く（同じ画素に複数点あれば平均）
    total = np.zeros(grid.x_mm.shape)
    count = np.zeros(grid.x_mm.shape)
    if len(points):
        rows, cols = to_pixel_index(points[:, 0], points[:, 1], grid)
        np.add.at(total, (rows, cols), values)
        np.add.at(count, (rows, cols), 1)
    with np.errstate(invalid="ignore"):
        raster = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    raster[~grid.inside_wafer] = np.nan
    return raster


def interpolate_channel(points: np.ndarray, values: np.ndarray, grid: PixelGrid, method: str,
                        config: Config) -> np.ndarray:
    raster = rasterize_points(points, values, grid)
    if method == "none" or len(points) < config.MIN_VALID_POINTS_PER_WAFER:
        return raster
    region = interpolation_region(points, grid, config)
    targets = np.column_stack([grid.x_mm[region], grid.y_mm[region]])
    estimated = np.full(len(targets), np.nan)
    if len(targets):
        if method == "nearest":
            estimated = griddata(points, values, targets, method="nearest")
        elif method == "linear":
            try:
                estimated = griddata(points, values, targets, method="linear")
            except (QhullError, ValueError):
                pass  # 一直線上の点など → 下の nearest 補完に任せる
            if config.LINEAR_FALLBACK_NEAREST and np.isnan(estimated).any():
                gap = np.isnan(estimated)
                estimated[gap] = griddata(points, values, targets[gap], method="nearest")
        elif method == "rbf":
            interpolator = RBFInterpolator(points, values, kernel=config.RBF_KERNEL,
                                           neighbors=min(config.RBF_NEIGHBORS, len(points)),
                                           smoothing=config.RBF_SMOOTHING)
            estimated = interpolator(targets)
    image = np.full(grid.x_mm.shape, np.nan)
    image[region] = estimated
    # 測定点そのものの画素は、補間範囲の端で外れても実測値を残す（外挿ではない）
    keep_measured = np.isnan(image) & ~np.isnan(raster)
    image[keep_measured] = raster[keep_measured]
    return image


def render_wafer(wafer_rows: pd.DataFrame, method: str, config: Config,
                 norm_params: dict[str, Any], grid: PixelGrid) -> dict[str, np.ndarray]:
    physical, normalized = [], []
    for channel in config.CHANNELS:
        points, values = channel_points(wafer_rows, channel, config.DUPLICATE_POLICY)
        channel_image = interpolate_channel(points, values, grid, method, config)
        physical.append(channel_image)
        normalized.append(normalize_values(channel_image, norm_params["channels"][channel]))
    physical_stack = np.stack(physical, axis=-1)      # (H, W, 3) 物理量 [nm]、範囲外は NaN
    normalized_stack = np.stack(normalized, axis=-1)  # (H, W, 3) 0～1、範囲外は NaN
    covered = ~np.isnan(normalized_stack)
    encoded = np.where(covered, config.VALID_PIXEL_MIN + (1 - config.VALID_PIXEL_MIN) * np.nan_to_num(normalized_stack), 0.0)
    encoded[~grid.inside_wafer] = 0.0
    valid_rows = wafer_rows[wafer_rows["point_valid"]]
    point_mask = ~np.isnan(rasterize_points(valid_rows[["Mark_PosX", "Mark_PosY"]].to_numpy(float),
                                            np.ones(len(valid_rows)), grid))
    return {"physical": physical_stack, "encoded": encoded.astype(np.float32),
            "covered": covered, "point_mask": point_mask}


def to_rgb_uint8(encoded: np.ndarray) -> np.ndarray:
    return np.round(np.clip(encoded, 0, 1) * 255).astype(np.uint8)
""")
md(r"""
### 6-3. 全 Wafer の画像化と保存

Wafer を1枚ずつ処理して PNG に保存し、メモリには画像を溜めません（ファイルの場所だけを持ちます）。
有効点が `MIN_VALID_POINTS_PER_WAFER` 未満の Wafer は除外して一覧に残します。
""")
code(r"""
def safe_name(text: Any, max_length: int = 40) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "_", str(text))[:max_length].strip("_") or "NA"


def generate_wafer_images(frame: pd.DataFrame, table: pd.DataFrame, config: Config,
                          norm_params: dict[str, Any], grid: PixelGrid) -> pd.DataFrame:
    records = []
    grouped_rows = frame.groupby("wafer_uid", sort=False)
    for wafer in tqdm(table.itertuples(index=False), total=len(table), desc="Wafer Map 画像化"):
        wafer_rows = grouped_rows.get_group(wafer.wafer_uid)
        if int(wafer_rows["point_valid"].sum()) < config.MIN_VALID_POINTS_PER_WAFER:
            records.append({"wafer_uid": wafer.wafer_uid, "image_path": None, "mask_path": None,
                            "skip_reason": f"有効点が {config.MIN_VALID_POINTS_PER_WAFER} 未満"})
            continue
        try:
            rendered = render_wafer(wafer_rows, config.INTERPOLATION_METHOD, config, norm_params, grid)
        except Exception as error:  # 1枚の失敗で全体を止めず、理由を残す
            records.append({"wafer_uid": wafer.wafer_uid, "image_path": None, "mask_path": None,
                            "skip_reason": f"画像化エラー: {error}"})
            continue
        stem = f"{wafer.wafer_uid}_{safe_name(wafer.Type)}_{safe_name(wafer.Wafer)}"
        image_path, mask_path = IMAGE_DIR / f"{stem}.png", MASK_DIR / f"{stem}_mask.png"
        Image.fromarray(to_rgb_uint8(rendered["encoded"]), mode="RGB").save(image_path)
        Image.fromarray(rendered["point_mask"].astype(np.uint8) * 255, mode="L").save(mask_path)
        records.append({"wafer_uid": wafer.wafer_uid, "image_path": str(image_path), "mask_path": str(mask_path),
                        "covered_pixel_ratio": float(rendered["covered"].all(axis=-1)[grid.inside_wafer].mean()),
                        "point_pixel_count": int(rendered["point_mask"].sum()), "skip_reason": None})
    return pd.DataFrame(records)


image_records = generate_wafer_images(data_df, wafer_table, CONFIG, NORMALIZATION_PARAMS, PIXEL_GRID)
wafer_table = wafer_table.drop(columns=[c for c in image_records.columns if c != "wafer_uid" and c in wafer_table],
                               errors="ignore").merge(image_records, on="wafer_uid", how="left")
skipped = wafer_table[wafer_table["image_path"].isna()]
target_wafers = wafer_table[wafer_table["image_path"].notna()].reset_index(drop=True)
GENERATED_IMAGE_COUNT = len(target_wafers)
print(f"生成画像数: {GENERATED_IMAGE_COUNT} / 入力Wafer数: {INPUT_WAFER_COUNT} / 除外: {len(skipped)}")
if len(skipped):
    display(skipped[["wafer_uid", *GROUP_KEYS, "valid_mark_count", "skip_reason"]])
print("target_wafers.shape:", target_wafers.shape)
target_wafers[["wafer_uid", "Type", "Wafer", "valid_mark_count", "covered_pixel_ratio", "point_pixel_count"]].head()
""")
md(r"""
### 6-4. 補間あり・なしの比較と Type ごとの例

上段が補間なし（測定点の画素だけ）、下段が補間あり（`INTERPOLATION_METHOD`）。
各チャネルは物理量 [nm] で表示し、灰色は未計測・Wafer 外です。
""")
code(r"""
def show_channel_comparison(wafer_uid: str, methods: list[str]) -> plt.Figure:
    wafer_rows = data_df[data_df["wafer_uid"] == wafer_uid]
    fig, axes = plt.subplots(len(methods), len(CONFIG.CHANNELS) + 1, figsize=(4 * (len(CONFIG.CHANNELS) + 1), 3.6 * len(methods)),
                             squeeze=False)
    extent = [-CONFIG.WAFFER_RADIUS_MM, CONFIG.WAFFER_RADIUS_MM, -CONFIG.WAFFER_RADIUS_MM, CONFIG.WAFFER_RADIUS_MM]
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("lightgray")
    for row, method in enumerate(methods):
        rendered = render_wafer(wafer_rows, method, CONFIG, NORMALIZATION_PARAMS, PIXEL_GRID)
        for col, channel in enumerate(CONFIG.CHANNELS):
            params = NORMALIZATION_PARAMS["channels"][channel]
            # origin="upper": 配列の row=0 を上に描く → 上が +Y になる（6節の座標系どおり）
            shown = axes[row, col].imshow(rendered["physical"][..., col], cmap=cmap, origin="upper", extent=extent,
                                          vmin=params["low"], vmax=params["high"])
            axes[row, col].set_title(f"{channel}（{method}）")
            fig.colorbar(shown, ax=axes[row, col], fraction=0.046, label="nm")
        axes[row, -1].imshow(to_rgb_uint8(rendered["encoded"]), origin="upper", extent=extent)
        axes[row, -1].set_title(f"DINOv2 入力 RGB（{method}）")
        for ax in axes[row]:
            ax.add_patch(plt.Circle((0, 0), CONFIG.WAFFER_RADIUS_MM, fill=False, color="black", lw=0.8))
            ax.set_xlabel("X [mm]")
            ax.set_ylabel("Y [mm]")
    fig.suptitle(f"{wafer_uid} の補間なし／補間ありの比較")
    fig.tight_layout()
    return fig


comparison_methods = ["none", CONFIG.INTERPOLATION_METHOD] if CONFIG.INTERPOLATION_METHOD != "none" else ["none"]
representative_uid = target_wafers.loc[min(CONFIG.REPRESENTATIVE_WAFER_INDEX, len(target_wafers) - 1), "wafer_uid"]
fig = show_channel_comparison(representative_uid, comparison_methods)
save_figure(fig, "06_interpolation_comparison")
plt.show()
""")
code(r"""
# Type ごとの Wafer Map（保存した PNG）と測定点マスクの例
examples = target_wafers.groupby("Type", sort=True).head(CONFIG.EXAMPLES_PER_TYPE).reset_index(drop=True)
extent = [-CONFIG.WAFFER_RADIUS_MM, CONFIG.WAFFER_RADIUS_MM, -CONFIG.WAFFER_RADIUS_MM, CONFIG.WAFFER_RADIUS_MM]
fig, axes = plt.subplots(2, len(examples), figsize=(3.2 * len(examples), 6.6), squeeze=False)
for col, wafer in enumerate(examples.itertuples(index=False)):
    axes[0, col].imshow(Image.open(wafer.image_path), origin="upper", extent=extent)
    axes[0, col].set_title(f"{wafer.Type}\n{wafer.Wafer}", fontsize=9)
    axes[1, col].imshow(Image.open(wafer.mask_path), cmap="gray", origin="upper", extent=extent)
    axes[1, col].set_title(f"測定点マスク（{wafer.point_pixel_count} 画素）", fontsize=9)
for ax in axes.ravel():
    ax.tick_params(labelsize=7)
fig.suptitle("Type ごとの Wafer Map（上: RGB、下: 測定点マスク）")
fig.tight_layout()
save_figure(fig, "06_wafer_maps_by_type")
plt.show()
""")

# =============================================================================
md(r"""
## 7. DINOv2-S/14-regによる特徴抽出

- モデル：`dinov2_vits14_reg`（facebookresearch/dinov2）。読み込みは `scripts/load_dinov2.py` を使い、
  持ち込んだ一式（`offline_bundle/`）があればネットを使わず、なければ torch.hub で取得します。
- 事前学習済み重みを使い、**全パラメータを freeze**（`requires_grad=False`）。学習・fine-tuning はしません。
- `model.eval()` と `torch.inference_mode()` で推論だけを行います。
- 入力は保存した PNG を読み、DINOv2 の事前学習と同じ **ImageNet の平均・標準偏差で正規化**します。
  ただし前述のとおり、R/G/B は自然画像の色ではなく Overlay の物理量です。
- `forward_features()` の戻り値のキーを表示してから、CLS・register・patch token を取り出します。
""")
code(r"""
def select_device(preference: str) -> torch.device:
    if preference != "auto":
        if preference == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA が使えません。DEVICE_PREFERENCE を 'auto' か 'cpu' にしてください")
        if preference == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS が使えません。DEVICE_PREFERENCE を 'auto' か 'cpu' にしてください")
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def find_scripts_dir() -> Path:
    for base in (NOTEBOOK_DIR, *NOTEBOOK_DIR.parents):
        if (base / "scripts" / "load_dinov2.py").is_file():
            return base / "scripts"
    raise FileNotFoundError("scripts/load_dinov2.py が見つかりません。リポジトリ内の notebooks/ から実行してください")


def load_frozen_model(device: torch.device) -> torch.nn.Module:
    scripts_dir = find_scripts_dir()
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from load_dinov2 import MODEL_NAME as loader_model_name, load_dinov2
    if loader_model_name != CONFIG.MODEL_NAME:
        raise ValueError(f"load_dinov2.py のモデル {loader_model_name} と CONFIG.MODEL_NAME {CONFIG.MODEL_NAME} が違います")
    try:
        model = load_dinov2("cpu")
    except Exception as error:
        raise RuntimeError(
            "DINOv2 を読み込めませんでした。ネットに接続できない場合は README の『重みの持ち込み』の手順で "
            f"offline_bundle/ を用意してください。\n元のエラー: {error}") from error
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(device).eval()


DEVICE = select_device(CONFIG.DEVICE_PREFERENCE)
model = load_frozen_model(DEVICE)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("デバイス:", DEVICE, "/ パラメータ数:", sum(p.numel() for p in model.parameters()), "/ 学習対象:", trainable)
print("patch size:", getattr(model, "patch_size", "?"), "/ register token 数:", getattr(model, "num_register_tokens", "?"))
assert trainable == 0, "freeze されていないパラメータがあります"
""")
code(r"""
class WaferImageDataset(Dataset):
    # 保存した PNG を1枚ずつ読み込む（全画像をメモリに置かない）
    def __init__(self, table: pd.DataFrame, path_column: str, mean: tuple[float, ...], std: tuple[float, ...]):
        self.paths = table[path_column].tolist()
        self.uids = table["wafer_uid"].tolist()
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = Path(self.paths[index])
        try:
            array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0  # マスク(L)は3チャネルに複製
        except OSError as error:
            raise OSError(f"画像を読めません: {path}") from error
        tensor = torch.from_numpy(array).permute(2, 0, 1)  # (H, W, C) → (C, H, W)
        return {"image": (tensor - self.mean) / self.std, "wafer_uid": self.uids[index]}


def make_loader(table: pd.DataFrame, path_column: str) -> DataLoader:
    generator = torch.Generator().manual_seed(CONFIG.SEED)
    dataset = WaferImageDataset(table, path_column, CONFIG.IMAGENET_MEAN, CONFIG.IMAGENET_STD)
    return DataLoader(dataset, batch_size=CONFIG.BATCH_SIZE, shuffle=False, num_workers=CONFIG.NUM_WORKERS,
                      generator=generator)


# 1枚だけ通して forward_features() の戻り値を確認する
probe_batch = next(iter(make_loader(target_wafers.head(1), "image_path")))
print("入力 tensor:", tuple(probe_batch["image"].shape), probe_batch["image"].dtype)
with torch.inference_mode():
    probe_output = model.forward_features(probe_batch["image"].to(DEVICE))
print("forward_features() のキー:")
for key, value in probe_output.items():
    print(f"  {key}: {tuple(value.shape) if torch.is_tensor(value) else type(value).__name__}")
missing_keys = [k for k in ("cls", "patch") if CONFIG.TOKEN_KEYS[k] not in probe_output]
if missing_keys:
    raise KeyError(f"必要な token が見つかりません: {[CONFIG.TOKEN_KEYS[k] for k in missing_keys]}。"
                   "CONFIG.TOKEN_KEYS を上のキーに合わせてください")
HAS_REGISTER = CONFIG.TOKEN_KEYS["register"] in probe_output
EMBED_DIM = int(probe_output[CONFIG.TOKEN_KEYS["cls"]].shape[-1])  # 次元数は出力から取得（固定しない）
GRID_SIDE = CONFIG.IMAGE_SIZE // CONFIG.PATCH_SIZE
N_PATCHES = int(probe_output[CONFIG.TOKEN_KEYS["patch"]].shape[1])
assert N_PATCHES == GRID_SIDE ** 2, f"patch 数 {N_PATCHES} が {GRID_SIDE}×{GRID_SIDE} と合いません"
print(f"埋め込み次元: {EMBED_DIM} / patch grid: {GRID_SIDE}×{GRID_SIDE} / register token: {HAS_REGISTER}")
""")
code(r"""
def extract_features(table: pd.DataFrame, path_column: str, save_patch_dir: Path | None,
                     description: str) -> dict[str, Any]:
    cls_list, register_list, patch_mean_list, uid_list = [], [], [], []
    with torch.inference_mode():
        for batch in tqdm(make_loader(table, path_column), desc=description):
            output = model.forward_features(batch["image"].to(DEVICE))
            cls = output[CONFIG.TOKEN_KEYS["cls"]].float().cpu()
            patch = output[CONFIG.TOKEN_KEYS["patch"]].float().cpu()      # (B, N_patch, D)
            cls_list.append(cls.numpy())
            patch_mean_list.append(patch.mean(dim=1).numpy())
            if HAS_REGISTER:
                register_list.append(output[CONFIG.TOKEN_KEYS["register"]].float().cpu().numpy())
            if save_patch_dir is not None:
                grid = patch.reshape(len(patch), GRID_SIDE, GRID_SIDE, -1).numpy()  # patch grid（上が +Y）
                for uid, patch_grid in zip(batch["wafer_uid"], grid):
                    np.save(save_patch_dir / f"{uid}_patch_tokens.npy", patch_grid.astype(np.float32))
            uid_list.extend(batch["wafer_uid"])
    cls_all = np.concatenate(cls_list)
    patch_mean_all = np.concatenate(patch_mean_list)
    return {
        "wafer_uid": uid_list,
        "cls": cls_all,
        "register": np.concatenate(register_list) if register_list else None,
        "patch_mean": patch_mean_all,
        "cls_patch_mean_concat": np.concatenate([cls_all, patch_mean_all], axis=1),
    }


set_seed(CONFIG.SEED)
token_features = extract_features(target_wafers, "image_path", PATCH_TOKEN_DIR if CONFIG.SAVE_PATCH_TOKENS else None,
                                  "DINOv2 特徴抽出（RGB）")
assert token_features["wafer_uid"] == target_wafers["wafer_uid"].tolist(), "Wafer の順序がずれています"
for name in ("cls", "register", "patch_mean", "cls_patch_mean_concat"):
    value = token_features[name]
    print(f"{name}: {None if value is None else value.shape}")
print("patch token（1 Wafer 分）:", (GRID_SIDE, GRID_SIDE, EMBED_DIM), "→", PATCH_TOKEN_DIR if CONFIG.SAVE_PATCH_TOKENS else "保存しない")

wafer_features_matrix = token_features[CONFIG.FEATURE_MODE]
FEATURE_DIM = int(wafer_features_matrix.shape[1])
print(f"代表特徴量: FEATURE_MODE={CONFIG.FEATURE_MODE} / shape={wafer_features_matrix.shape}")
""")
code(r"""
# 計測レイアウトの影響確認用: 測定点マスク画像（値の情報なし）からも同じモデルで特徴量を出す
mask_features_matrix = None
if CONFIG.LAYOUT_CHECK_WITH_MASK_FEATURES:
    mask_token_features = extract_features(target_wafers, "mask_path", None, "DINOv2 特徴抽出（マスクのみ）")
    mask_features_matrix = mask_token_features[CONFIG.FEATURE_MODE]
    print("mask_features_matrix.shape:", mask_features_matrix.shape)
""")

# =============================================================================
md(r"""
## 8. 特徴量とメタデータの保存

1行 = 1 Wafer の特徴量テーブルを parquet と CSV で保存します。あわせて次も保存します。

| ファイル | 内容 |
|---|---|
| `wafer_features.parquet` / `.csv` | メタデータ ＋ `feature_0000` 以降の代表特徴量 |
| `token_features.npz` | CLS・register・patch平均・連結の全 token 特徴量（wafer_uid 順） |
| `patch_tokens/*.npy` | Wafer ごとの patch token（patch grid 形） |
| `normalization_params.json` | 画像化の正規化パラメータ |
| `processing_config.json` | 実行時の設定 |
| `feature_metadata.json` | モデル・token の形・列の説明 |
""")
code(r"""
def build_feature_table(table: pd.DataFrame, features: np.ndarray, config: Config) -> pd.DataFrame:
    metadata_columns = ["wafer_uid", *config.GROUP_KEYS,
                        *[c for c in config.OPTIONAL_METADATA_COLUMNS if c in table.columns and c not in config.GROUP_KEYS],
                        "valid_shot_count", "valid_mark_count", "image_path", "mask_path"]
    meta = table[list(dict.fromkeys(metadata_columns))].copy()
    meta["feature_extraction_model"] = config.MODEL_NAME
    meta["feature_mode"] = config.FEATURE_MODE
    meta["feature_dimension"] = features.shape[1]
    feature_frame = pd.DataFrame(features.astype(np.float32),
                                 columns=[f"feature_{i:04d}" for i in range(features.shape[1])])
    return pd.concat([meta.reset_index(drop=True), feature_frame], axis=1)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")


feature_table = build_feature_table(target_wafers, wafer_features_matrix, CONFIG)
feature_table.to_parquet(OUTPUT_DIR / "wafer_features.parquet", index=False)
feature_table.to_csv(OUTPUT_DIR / "wafer_features.csv", index=False, encoding="utf-8-sig")  # Excel で文字化けしないよう BOM 付き
np.savez_compressed(OUTPUT_DIR / "token_features.npz", wafer_uid=np.array(token_features["wafer_uid"]),
                    **{k: v for k, v in token_features.items() if k != "wafer_uid" and v is not None})
write_json(OUTPUT_DIR / "normalization_params.json", NORMALIZATION_PARAMS)
write_json(OUTPUT_DIR / "processing_config.json", {
    "config": asdict(CONFIG), "channel_definitions": CHANNEL_DEFINITIONS, "excel_path": EXCEL_PATH,
    "excel_sha256": EXCEL_SHA256_BEFORE, "device": str(DEVICE), "executed_at": datetime.now().isoformat(timespec="seconds"),
    "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                 "pandas": pd.__version__}})
bundle_commit_file = find_scripts_dir().parent / "offline_bundle" / "dinov2" / "COMMIT.txt"
write_json(OUTPUT_DIR / "feature_metadata.json", {
    "model_name": CONFIG.MODEL_NAME, "hub_repo": "facebookresearch/dinov2",
    "dinov2_code_commit": bundle_commit_file.read_text().strip() if bundle_commit_file.is_file() else "torch.hub の main",
    "frozen": True, "training": "なし（推論のみ）", "input_size": [CONFIG.IMAGE_SIZE, CONFIG.IMAGE_SIZE],
    "input_normalization": {"mean": CONFIG.IMAGENET_MEAN, "std": CONFIG.IMAGENET_STD},
    "rgb_channels": {color: {"channel": ch, **CHANNEL_DEFINITIONS[ch]} for color, ch in zip("RGB", CONFIG.CHANNELS)},
    "rgb_note": "RGB は自然画像の色ではなく Overlay の物理量",
    "forward_features_keys": list(probe_output.keys()), "token_keys": CONFIG.TOKEN_KEYS,
    "embed_dim": EMBED_DIM, "patch_grid": [GRID_SIDE, GRID_SIDE], "register_tokens": HAS_REGISTER,
    "token_shapes": {k: (None if v is None else list(v.shape)) for k, v in token_features.items() if k != "wafer_uid"},
    "feature_mode": CONFIG.FEATURE_MODE, "feature_dimension": FEATURE_DIM,
    "feature_columns": f"feature_0000 ～ feature_{FEATURE_DIM - 1:04d}",
    "patch_token_files": "patch_tokens/<wafer_uid>_patch_tokens.npy (grid_y, grid_x, D)、grid の行0が +Y 側",
    "pixel_encoding": {"valid": [CONFIG.VALID_PIXEL_MIN, 1.0], "unmeasured_or_outside": 0.0}})
print("feature_table.shape:", feature_table.shape)
print("保存先:", sorted(p.name for p in OUTPUT_DIR.iterdir()))
""")

# =============================================================================
md(r"""
## 9. 抽出結果の可視化と妥当性確認

Type によって測定位置・Shot数・Mark数が違うため、**特徴量が Overlay の模様ではなく計測レイアウトの違いだけで分かれている**おそれがあります。
次の3つで確認します。

1. 代表 Wafer の元測定点・各チャネル画像・patch 特徴量の L2 ノルム
2. Type ごとの特徴量分布、有効点数と特徴量の相関
3. **マスク画像（値の情報なし）から出した特徴量**との比較：RGB 特徴量の Wafer 間距離がマスク特徴量の距離とほぼ同じなら、レイアウトの影響が強いと判断できます
""")
code(r"""
def show_representative(wafer_uid: str) -> plt.Figure:
    wafer_rows = data_df[(data_df["wafer_uid"] == wafer_uid) & data_df["point_valid"]]
    rendered = render_wafer(data_df[data_df["wafer_uid"] == wafer_uid], CONFIG.INTERPOLATION_METHOD, CONFIG,
                            NORMALIZATION_PARAMS, PIXEL_GRID)
    patch_grid = np.load(PATCH_TOKEN_DIR / f"{wafer_uid}_patch_tokens.npy") if CONFIG.SAVE_PATCH_TOKENS else None
    radius = CONFIG.WAFFER_RADIUS_MM
    extent = [-radius, radius, -radius, radius]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    ax = axes[0, 0]
    scatter = ax.scatter(wafer_rows["Mark_PosX"], wafer_rows["Mark_PosY"], c=wafer_rows["magnitude"], s=6, cmap="viridis")
    ax.quiver(wafer_rows["Mark_PosX"], wafer_rows["Mark_PosY"], wafer_rows["measX"], wafer_rows["measY"],
              angles="xy", scale_units="xy", scale=None, width=0.002, alpha=0.6)
    fig.colorbar(scatter, ax=ax, label="magnitude [nm]")
    ax.set_title("元の測定点（色: magnitude、矢印: X,Y）")
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("lightgray")
    for ax, index in zip([axes[0, 1], axes[0, 2], axes[1, 0]], range(3)):
        channel = CONFIG.CHANNELS[index]
        params = NORMALIZATION_PARAMS["channels"][channel]
        shown = ax.imshow(rendered["physical"][..., index], cmap=cmap, origin="upper", extent=extent,
                          vmin=params["low"], vmax=params["high"])
        fig.colorbar(shown, ax=ax, label="nm")
        ax.set_title(f"{channel} 画像（{CONFIG.INTERPOLATION_METHOD}）")
    axes[1, 1].imshow(rendered["point_mask"], cmap="gray", origin="upper", extent=extent)
    axes[1, 1].set_title(f"測定点マスク（{int(rendered['point_mask'].sum())} 画素）")
    if patch_grid is not None:
        norm_map = np.linalg.norm(patch_grid, axis=-1)
        shown = axes[1, 2].imshow(norm_map, cmap="magma", origin="upper", extent=extent)
        fig.colorbar(shown, ax=axes[1, 2], label="L2 norm")
        axes[1, 2].set_title(f"patch 特徴量の L2 ノルム（{GRID_SIDE}×{GRID_SIDE}）")
    for ax in axes.ravel():
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="black", lw=0.8))
        ax.set(xlim=(-radius, radius), ylim=(-radius, radius), aspect="equal", xlabel="X [mm]", ylabel="Y [mm]")
    meta = target_wafers.set_index("wafer_uid").loc[wafer_uid]
    fig.suptitle(f"代表Wafer {wafer_uid}: Type={meta['Type']} Wafer={meta['Wafer']} 有効点={meta['valid_mark_count']}")
    fig.tight_layout()
    return fig


fig = show_representative(representative_uid)
save_figure(fig, "09_representative_wafer")
plt.show()
""")
code(r"""
feature_norms = np.linalg.norm(wafer_features_matrix, axis=1)
check_df = target_wafers[["wafer_uid", "Type", "valid_mark_count", "valid_shot_count"]].copy()
check_df["feature_l2_norm"] = feature_norms
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
sns.boxplot(data=check_df, x="Type", y="feature_l2_norm", ax=axes[0])
axes[0].set_title("Type ごとの特徴量 L2 ノルム")
sample_dims = [0, 1, 2, 3]  # 先頭の数次元の分布（各次元に物理的な意味はない）
long = pd.DataFrame(wafer_features_matrix[:, sample_dims], columns=[f"feature_{d:04d}" for d in sample_dims])
long["Type"] = check_df["Type"].to_numpy()
sns.violinplot(data=long.melt(id_vars="Type"), x="variable", y="value", hue="Type", ax=axes[1], cut=0)
axes[1].set_title("Type ごとの特徴量分布（先頭4次元）")
order = np.argsort(check_df["Type"].astype(str).to_numpy(), kind="stable")
normalized = wafer_features_matrix / np.maximum(np.linalg.norm(wafer_features_matrix, axis=1, keepdims=True), 1e-12)
sns.heatmap((normalized @ normalized.T)[np.ix_(order, order)], cmap="viridis", ax=axes[2],
            xticklabels=False, yticklabels=False)
axes[2].set_title("Wafer 間のコサイン類似度（Type 順に並べ替え）")
fig.tight_layout()
save_figure(fig, "09_feature_distribution_by_type")
plt.show()
""")
code(r"""
def pairwise_cosine_distance(matrix: np.ndarray) -> np.ndarray:
    unit = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    distances = 1.0 - unit @ unit.T
    np.fill_diagonal(distances, 0.0)
    return np.clip(distances, 0.0, 2.0)  # 丸め誤差で負になるのを防ぐ


def type_separation(matrix: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    result = {"silhouette_by_type": np.nan, "leave_one_out_1nn_type_accuracy": np.nan}
    if len(np.unique(labels)) < 2 or len(labels) < 3:
        return result
    distances = pairwise_cosine_distance(matrix)
    result["silhouette_by_type"] = float(silhouette_score(distances, labels, metric="precomputed"))
    np.fill_diagonal(distances, np.inf)
    result["leave_one_out_1nn_type_accuracy"] = float((labels[distances.argmin(axis=1)] == labels).mean())
    return result


type_labels = target_wafers["Type"].astype(str).to_numpy()
layout_check = {"RGB特徴量": type_separation(wafer_features_matrix, type_labels)}
if mask_features_matrix is not None and len(target_wafers) >= 3:
    layout_check["マスク特徴量（レイアウトのみ）"] = type_separation(mask_features_matrix, type_labels)
    upper = np.triu_indices(len(target_wafers), k=1)
    rho = spearmanr(pairwise_cosine_distance(wafer_features_matrix)[upper],
                    pairwise_cosine_distance(mask_features_matrix)[upper]).statistic
    print(f"RGB特徴量とマスク特徴量の Wafer 間距離の順位相関: {rho:.3f}"
          "（1 に近いほど、RGB 特徴量がレイアウトで決まっている）")
display(pd.DataFrame(layout_check).T.round(3))

# 有効点数と特徴量の主成分の相関（測定密度だけで特徴量が動いていないか）
pc1 = PCA(n_components=1, random_state=CONFIG.SEED).fit_transform(StandardScaler().fit_transform(wafer_features_matrix))[:, 0]
print(f"有効Mark数と特徴量PC1の相関: {np.corrcoef(check_df['valid_mark_count'], pc1)[0, 1]:.3f}")
print("読み方: Type の分離（シルエット・1NN正解率）がマスク特徴量でも同じくらい高い場合、"
      "Type 差は計測レイアウトによる可能性が高い。Type 内での比較や TYPE_CENTERING=True を検討する。")
""")

# =============================================================================
md(r"""
## 10. PCAおよびUMAPによる次元圧縮

- 代表特徴量（`FEATURE_MODE`）を標準化してから PCA（`STANDARDIZE_FEATURES`）。
- `TYPE_CENTERING=True` にすると Type ごとの平均を引いてから圧縮し、Type 差を除いた比較ができます。
- UMAP は umap-learn が使える場合だけ実行します（`random_state` を固定）。
""")
code(r"""
def prepare_embedding_input(matrix: np.ndarray, labels: np.ndarray, config: Config) -> np.ndarray:
    prepared = matrix.astype(np.float64).copy()
    if config.TYPE_CENTERING:
        for label in np.unique(labels):
            prepared[labels == label] -= prepared[labels == label].mean(axis=0)
    if config.STANDARDIZE_FEATURES:
        prepared = StandardScaler().fit_transform(prepared)
    return prepared


embedding_input = prepare_embedding_input(wafer_features_matrix, type_labels, CONFIG)
n_components = max(1, min(CONFIG.PCA_MAX_COMPONENTS, embedding_input.shape[0] - 1, embedding_input.shape[1]))
pca = PCA(n_components=n_components, random_state=CONFIG.SEED)
pca_scores = pca.fit_transform(embedding_input)
print("embedding_input.shape:", embedding_input.shape, "/ pca_scores.shape:", pca_scores.shape)
print("累積寄与率（先頭10）:", np.round(np.cumsum(pca.explained_variance_ratio_)[:10], 3))

umap_coords = None
if UMAP_AVAILABLE and len(embedding_input) >= 4:
    reducer = umap.UMAP(n_neighbors=min(CONFIG.UMAP_N_NEIGHBORS, len(embedding_input) - 1),
                        min_dist=CONFIG.UMAP_MIN_DIST, random_state=CONFIG.SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # random_state 指定時の並列無効化の警告を抑える
        umap_coords = reducer.fit_transform(embedding_input)
    print("umap_coords.shape:", umap_coords.shape)
else:
    print("UMAP は実行しません（umap-learn がない、または Wafer が4枚未満）")

embedding_df = target_wafers[["wafer_uid", *GROUP_KEYS, "valid_mark_count"]].copy()
embedding_df["PC1"], embedding_df["PC2"] = pca_scores[:, 0], pca_scores[:, 1] if n_components > 1 else 0.0
if umap_coords is not None:
    embedding_df["UMAP1"], embedding_df["UMAP2"] = umap_coords[:, 0], umap_coords[:, 1]
""")
code(r"""
def scatter_by(ax: plt.Axes, frame: pd.DataFrame, x: str, y: str, hue: str, title: str) -> None:
    numeric = pd.api.types.is_numeric_dtype(frame[hue]) and frame[hue].nunique() > 10
    sns.scatterplot(data=frame, x=x, y=y, hue=hue, palette="viridis" if numeric else "tab10", s=40, ax=ax)
    ax.set_title(title)
    ax.legend(fontsize=7, title=hue, title_fontsize=8, loc="best")


panels = [("PC1", "PC2", "PCA")] + ([("UMAP1", "UMAP2", "UMAP")] if umap_coords is not None else [])
hues = ["Type", "valid_mark_count", "EqpId"]
fig, axes = plt.subplots(len(panels), len(hues), figsize=(5.2 * len(hues), 4.6 * len(panels)), squeeze=False)
for row, (x, y, name) in enumerate(panels):
    for col, hue in enumerate(hues):
        scatter_by(axes[row, col], embedding_df, x, y, hue, f"{name}（色: {hue}）")
fig.tight_layout()
save_figure(fig, "10_pca_umap")
plt.show()

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(np.arange(1, n_components + 1), np.cumsum(pca.explained_variance_ratio_), marker="o", ms=3)
ax.set(xlabel="主成分数", ylabel="累積寄与率", title="PCA の累積寄与率", ylim=(0, 1.02))
save_figure(fig, "10_pca_explained_variance")
plt.show()
""")

# =============================================================================
md(r"""
## 11. k-means・DBSCAN・HDBSCANによるクラスタリング

- 入力は PCA の先頭 `CLUSTER_PCA_COMPONENTS` 成分です（高次元のまま距離を使うと不安定なため）。
- k-means：`KMEANS_N_CLUSTERS=None` ならシルエット係数が最大の k を選びます。
- DBSCAN：`DBSCAN_EPS=None` なら k 距離の分位点から eps を決めます。−1 はノイズです。
- HDBSCAN：初期値は scikit-learn 版（`HDBSCAN_BACKEND="hdbscan"` で hdbscan パッケージ）。
- 最後に、クラスタと Type の対応表を見て、**クラスタが Type（レイアウト）をなぞっているだけでないか**を確認します。
""")
code(r"""
cluster_input = pca_scores[:, :min(CONFIG.CLUSTER_PCA_COMPONENTS, pca_scores.shape[1])]
n_wafers = len(cluster_input)
print("cluster_input.shape:", cluster_input.shape)
cluster_labels: dict[str, np.ndarray] = {}

# --- k-means ---
if n_wafers >= 3:
    candidate_k = range(2, max(3, min(CONFIG.KMEANS_MAX_CLUSTERS, n_wafers - 1) + 1))
    silhouettes = {}
    for k in candidate_k:
        labels = KMeans(n_clusters=k, n_init=10, random_state=CONFIG.SEED).fit_predict(cluster_input)
        silhouettes[k] = silhouette_score(cluster_input, labels) if len(np.unique(labels)) > 1 else np.nan
    chosen_k = CONFIG.KMEANS_N_CLUSTERS or max(silhouettes, key=lambda k: np.nan_to_num(silhouettes[k], nan=-1))
    cluster_labels["kmeans"] = KMeans(n_clusters=chosen_k, n_init=10, random_state=CONFIG.SEED).fit_predict(cluster_input)
    print("k ごとのシルエット係数:", {k: round(v, 3) for k, v in silhouettes.items()}, "→ k =", chosen_k)
else:
    print("Wafer が3枚未満のため k-means は実行しません")

# --- DBSCAN ---
min_samples = min(CONFIG.DBSCAN_MIN_SAMPLES, max(2, n_wafers - 1))
if n_wafers > min_samples:
    k_distances = np.sort(NearestNeighbors(n_neighbors=min_samples).fit(cluster_input)
                          .kneighbors(cluster_input)[0][:, -1])
    dbscan_eps = CONFIG.DBSCAN_EPS or float(np.quantile(k_distances, CONFIG.DBSCAN_EPS_QUANTILE))
    cluster_labels["dbscan"] = DBSCAN(eps=dbscan_eps, min_samples=min_samples).fit_predict(cluster_input)
    print(f"DBSCAN: eps={dbscan_eps:.3f}, min_samples={min_samples}")

# --- HDBSCAN ---
min_cluster_size = min(CONFIG.HDBSCAN_MIN_CLUSTER_SIZE, max(2, n_wafers - 1))
if n_wafers > min_cluster_size:
    if CONFIG.HDBSCAN_BACKEND == "hdbscan":
        import hdbscan
        cluster_labels["hdbscan"] = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(cluster_input)
    else:
        cluster_labels["hdbscan"] = HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(cluster_input)
    print(f"HDBSCAN（{CONFIG.HDBSCAN_BACKEND}）: min_cluster_size={min_cluster_size}")

for name, labels in cluster_labels.items():
    embedding_df[f"cluster_{name}"] = labels
    print(f"{name}: クラスタ数 {len(set(labels) - {-1})}、ノイズ {int((labels == -1).sum())} 枚")
embedding_df.to_csv(OUTPUT_DIR / "wafer_clusters.csv", index=False, encoding="utf-8-sig")
""")
code(r"""
if cluster_labels:
    x_col, y_col = ("UMAP1", "UMAP2") if umap_coords is not None else ("PC1", "PC2")
    fig, axes = plt.subplots(1, len(cluster_labels) + (1 if n_wafers > min_samples else 0),
                             figsize=(5.2 * (len(cluster_labels) + 1), 4.6), squeeze=False)
    for ax, name in zip(axes[0], cluster_labels):
        frame = embedding_df.assign(cluster=embedding_df[f"cluster_{name}"].astype(str))
        sns.scatterplot(data=frame, x=x_col, y=y_col, hue="cluster", style="Type", palette="tab10", s=50, ax=ax)
        ax.set_title(f"{name}（色: クラスタ、形: Type）")
        ax.legend(fontsize=7, loc="best")
    if n_wafers > min_samples:
        axes[0, -1].plot(k_distances)
        axes[0, -1].axhline(dbscan_eps, color="red", ls="--", label=f"eps={dbscan_eps:.2f}")
        axes[0, -1].set(title=f"DBSCAN の k 距離（k={min_samples}）", xlabel="Wafer（昇順）", ylabel="距離")
        axes[0, -1].legend()
    fig.tight_layout()
    save_figure(fig, "11_clustering")
    plt.show()
    for name in cluster_labels:
        print(f"--- {name} と Type の対応 ---")
        display(pd.crosstab(embedding_df[f"cluster_{name}"], embedding_df["Type"]))
""")

# =============================================================================
md(r"""
## 12. 最終確認

件数・特徴量の健全性を表示し、assert で確認します。最後に代表 Wafer の図と PCA・UMAP をまとめて表示します。
""")
code(r"""
shots_per_wafer = structure["shots_per_wafer"]
marks_per_shot = structure["marks_per_shot"]
feature_values = feature_table.filter(regex=r"^feature_\d{4}$").to_numpy()
nonfinite_rows = int((~np.isfinite(feature_values)).any(axis=1).sum())
duplicate_uid_rows = int(feature_table["wafer_uid"].duplicated().sum())
duplicate_key_rows = int(feature_table.duplicated(subset=GROUP_KEYS).sum())
identical_feature_rows = int(len(feature_values) - len(np.unique(feature_values.round(6), axis=0)))
EXCEL_SHA256_AFTER = file_sha256(EXCEL_PATH)

print("=" * 60)
print(f"読み込んだ総行数        : {TOTAL_ROWS_READ}")
print(f"Wafer数（グループ数）    : {INPUT_WAFER_COUNT}")
print(f"Type数                  : {data_df['Type'].nunique()}")
print("Type別Wafer数           :", wafer_table.groupby("Type").size().to_dict())
print("Type別Shot数の統計:")
print(shots_per_wafer.groupby("Type")["shot_count"].describe().round(2).to_string())
print("Shot別Mark数の統計:")
print(marks_per_shot["mark_count"].describe().round(2).to_string())
print(f"有効測定点数            : {FINAL_VALID_POINT_COUNT}（ステータス判定のみでは {VALID_POINT_COUNT}）")
print(f"無効測定点数            : {TOTAL_ROWS_READ - FINAL_VALID_POINT_COUNT}（ステータス判定のみでは {INVALID_POINT_COUNT}）")
print(f"生成画像数              : {GENERATED_IMAGE_COUNT}（除外 {len(skipped)}）")
print(f"特徴量行数              : {len(feature_table)}")
print(f"特徴量次元数            : {FEATURE_DIM}（FEATURE_MODE={CONFIG.FEATURE_MODE}）")
print(f"NaN/inf を含む特徴量行数 : {nonfinite_rows}")
print(f"wafer_uid の重複行数     : {duplicate_uid_rows} / グループキーの重複行数: {duplicate_key_rows}")
print(f"特徴量が完全一致する行数 : {identical_feature_rows}（別Waferで同じ特徴量になっていないか）")
print(f"元Excelの変更           : {'なし' if EXCEL_SHA256_AFTER == EXCEL_SHA256_BEFORE else 'あり（要確認）'}")
print("=" * 60)

assert len(feature_table) == INPUT_WAFER_COUNT - len(skipped), \
    f"特徴量行数 {len(feature_table)} が 入力Wafer数 {INPUT_WAFER_COUNT} − 除外 {len(skipped)} と一致しません"
if len(skipped) == 0:
    assert len(feature_table) == INPUT_WAFER_COUNT, "入力Wafer数と特徴量行数が一致しません"
assert nonfinite_rows == 0, "特徴量に NaN または inf があります"
assert duplicate_uid_rows == 0 and duplicate_key_rows == 0, "同じ Wafer の特徴量が重複しています"
assert EXCEL_SHA256_AFTER == EXCEL_SHA256_BEFORE, "元のExcelファイルが変更されています"
assert len(list(IMAGE_DIR.glob("*.png"))) >= GENERATED_IMAGE_COUNT and len(list(MASK_DIR.glob("*.png"))) >= GENERATED_IMAGE_COUNT
print("すべての確認に合格しました")
""")
code(r"""
fig = show_representative(representative_uid)
plt.show()
fig, axes = plt.subplots(1, 2 if umap_coords is not None else 1, figsize=(11, 4.6), squeeze=False)
scatter_by(axes[0, 0], embedding_df, "PC1", "PC2", "Type", "PCA（色: Type）")
if umap_coords is not None:
    scatter_by(axes[0, 1], embedding_df, "UMAP1", "UMAP2", "Type", "UMAP（色: Type）")
fig.tight_layout()
save_figure(fig, "12_final_pca_umap")
plt.show()
print("図の保存先:", FIGURE_DIR, sorted(p.name for p in FIGURE_DIR.glob("*.png")))
""")

# =============================================================================
notebook = nbformat.v4.new_notebook(cells=cells)
notebook.metadata["kernelspec"] = {"name": KERNEL_NAME, "display_name": KERNEL_DISPLAY_NAME, "language": "python"}
notebook.metadata["language_info"] = {"name": "python"}
NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
nbformat.validate(notebook)
nbformat.write(notebook, NOTEBOOK_PATH)
print(f"作成: {NOTEBOOK_PATH}（{len(cells)} セル）")
