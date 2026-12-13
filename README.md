# DINOv2評価Notebook用の実行環境

## 目的

社内のWindows端末（Windows Server 2019 / Windows 11）で動かしている DINOv2 評価用Notebookを、
このMacでも同じバージョンの組み合わせで動かすための環境です。Notebook本体はここには含みません。

## バージョンの対応

| 項目 | 元端末（Windows） | このMac |
|---|---|---|
| Python | 3.14.8（`C:\Program Files\Python314`、システム全体） | 3.14.8（uv で導入、`.venv` に仮想環境） |
| torch | 2.9.0 | 2.9.0 |
| torchvision | 0.24.0 | 0.24.0 |
| numba | 0.63.1 | 0.63.1 |
| llvmlite | 0.46.0 | 0.46.0 |
| umap-learn | 0.6.0 | 0.6.0 |
| pynndescent | 0.8.0 | 0.8.0 |
| その他（numpy など） | 未確認 | `requirements-lock-mac.txt` に記録 |

- 固定している6つは `requirements-admin.txt`（元端末と同じ内容）。
- その他は `requirements-notebook.txt`。元端末の版が分からないため固定していません。
  元端末で `python -m pip freeze` を取り、その値で固定するのが確実です。
- Macで実際に入った版はすべて `requirements-lock-mac.txt` にあります（2026-12-10 時点：numpy 2.3.5、pandas 3.1.2、scikit-learn 1.10.0 など）。

## 使い方（このMac）

```bash
cd ~/04_プログラミング/ClaudeCode/GitHub/dinov2-eval-env
.venv/bin/jupyter lab
```

Notebookのカーネルは「Python 3.14.8 (DINOv2評価)」を選びます。環境の確認は次で行えます。

```bash
.venv/bin/python scripts/check_env.py
```

## 作り直す手順（このMac）

```bash
brew install uv
uv python install 3.14.8
uv venv --python 3.14.8 .venv
uv pip install --python .venv/bin/python -r requirements-lock-mac.txt
.venv/bin/python -m ipykernel install --user --name dinov2-eval --display-name "Python 3.14.8 (DINOv2評価)"
```

## DINOv2-S/14-reg の読み込み

`scripts/load_dinov2.py` の `load_dinov2()` を使います。

1. `offline_bundle/` があれば、ネットを使わずにそこから読み込みます。
2. なければ `torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg")` で取得します。

Notebookからは次のように呼びます。

```python
import sys; sys.path.insert(0, r"<このフォルダ>/scripts")
from load_dinov2 import load_dinov2
model = load_dinov2()          # Macで速くしたい場合は load_dinov2("mps")
```

## Overlay計測データの特徴量抽出Notebook

`notebooks/overlay_wafer_dinov2_features.ipynb` は、Excel の RawData シート（Wafer・Shot・Mark 単位の Overlay 計測値）を
Wafer ごとの Map 画像にし、DINOv2-S/14-reg（学習なし）で Wafer 単位の特徴量を取り出します。

1. 入力Excelを `notebooks/data/overlay_rawdata.xlsx` に置くか、環境変数 `OVERLAY_EXCEL_PATH` で場所を指定する。
2. Jupyter で Notebook を開き、カーネル「Python 3.14.8 (DINOv2評価)」で上から順に実行する。
3. 結果は `notebooks/output/` に出る（特徴量の parquet・CSV、正規化パラメータ、設定、画像、マスク、図）。

- 社内のWindows端末で実行する手順は [docs/run-guide/社内端末での実行手順書.html](docs/run-guide/社内端末での実行手順書.html) にあります
  （ファイルの持ち込み、ライブラリの確認と不足分の導入、実行、結果の確認、困ったとき）。
  不足分の導入では、管理者が入れた numba などと両立させるため `constraints-admin.txt` を使います。
- 設定は Notebook 第1節の `Config` にまとめてあり、冒頭の「要確認事項」に実データで確かめるべき点を書いています。
- 元のExcelは変更しません（実行前後のハッシュ値を比べて確認します）。
- Notebook 本体は `tools/build_overlay_notebook.py` から作ります。中身を変えるときはこちらを編集し、
  `.venv/bin/python tools/build_overlay_notebook.py` で作り直してください（Notebook は実行結果なしで保存）。
- `data/`・`output/` と Excel ファイルは `.gitignore` で登録対象から外しています。社内データを登録しないためです。
- このMacでは実データがないため、列名を合わせた検証用データ（リポジトリには含めない）で最後まで動くことだけを確認しています。

## 社内ネットワークで取得できない場合（重みの持ち込み）

torch.hub は「GitHubからコード」「dl.fbaipublicfiles.com から重み（約84MB）」の2つを取りに行きます。
どちらかが社内で遮断されていると読み込めません。

### 推奨：持ち込み一式を作る

1. ネットにつながる端末で `python scripts/make_offline_bundle.py` を実行する。
   `offline_bundle/` に次ができます（標準ライブラリだけで動くので、Windowsでも実行できます）。
   - `dinov2/` … コード（版を `7764ea0f912e53c92e82eb78a2a1631e92725fc8` に固定）
   - `dinov2_vits14_reg4_pretrain.pth` … 重み
   - `SHA256SUMS.txt` … 確認用の値
2. `offline_bundle/` を社内の規定に沿った方法（承認済みの媒体・共有フォルダなど）で社内端末へ移す。
3. 社内端末で壊れていないか確かめる。
   ```powershell
   Get-FileHash .\offline_bundle\dinov2_vits14_reg4_pretrain.pth -Algorithm SHA256
   ```
   `F433177089A681826F849F194ECE3BB48F4D63FB38D32FC837E3DC7A4E5641FB` と一致すればOK。
4. `scripts/load_dinov2.py` と同じ場所関係に置くか、環境変数 `DINOV2_BUNDLE_DIR` に一式のフォルダを指定する。

この方法は `torch.hub.load(..., source="local")` と `load_state_dict` を使うので、ネットに一切つながりません
（このMacでネット接続を遮断した状態で読み込み、オンライン取得と出力が完全一致することを確認済み）。

### 代わりの方法：キャッシュを丸ごとコピーする

オンライン端末の `~/.cache/torch/hub`（Windowsは `%USERPROFILE%\.cache\torch\hub`）を同じ場所へコピーする方法もあります。
ただし torch.hub は最初にGitHubへ問い合わせるため、社内プロキシが接続を「拒否」ではなく「エラー応答」で返すと失敗することがあります。
確実なのは上の推奨手順です。

## 注意事項

- Windowsの torch は PyPI標準ではCPU版、MacはCPU＋MPS（Apple GPU）版です。版番号は同じでも中身のビルドは別物で、
  計算結果が小数点以下でわずかに違う可能性があります。
- HDBSCAN は `hdbscan` パッケージ（0.8.44）と scikit-learn の `sklearn.cluster.HDBSCAN` の両方が使えます。
- 認証情報は不要です。社内データ（画像など）はこのフォルダへ置かず、GitHubへも登録しないでください。
- DINOv2 のコードと重みは Apache License 2.0 です（`offline_bundle/dinov2/LICENSE`）。

## 合成データによる検証

Zernike 多項式で作った正解つき合成 Wafer 1万枚で、DINOv2 特徴量・UMAP・HDBSCAN がモードの組み合わせを見分けられるかを確かめました。
追加検証として、符号だけが違う傾向（+X:Z7 と −X:Z7 など）を見分けられるかも確かめました。符号の反転が左右の鏡像に当たるモード（Z2・Z6・Z7）は、DINOv2 ではまとまりやすくなります。
詳細は [validation/zernike_synthetic/README.md](validation/zernike_synthetic/README.md) と報告書を参照してください。

量産を想定し、10〜16 個のモードをランダムに混ぜて Zernike では表せない異常傾向を重ねた検証も行いました。
この条件では UMAP＋HDBSCAN による教師なしの分類はできませんでした（ARI 0.15 以下）。詳細は [validation/zernike_mixed/README.md](validation/zernike_mixed/README.md) を参照してください。

ショット4点計測を想定し、DINOv2 に入れる画像を「全マークまとめて1枚」「マークごとに4枚」「Shot 成分に分解して2枚」の3通りで比べた検証も行いました。
マークを分ける（またはShot成分に分解する）と、Shot 成分だけが違うグループまで分かれ（UMAP＋HDBSCAN の ARI 0.71 → 0.99）、Shot 内の異常も拾いやすくなります。
詳細は [validation/shot4_channels/README.md](validation/shot4_channels/README.md) を参照してください。

量産で、成膜・熱処理チャンバーの組み合わせ（チャンバー間で歪みが回転・反転するものを含む）を、人が指定した数のグループにまとめて FB したときの OVL 改善量を、11 手法で比べる模擬も行いました。
FB 係数を階層クラスタリング（Ward）でまとめる方法が、どのグループ数でも最大でした。装置だけで分けると、同じ 4 グループでも改善量は約半分です。
詳細は [validation/process_grouping_fb/README.md](validation/process_grouping_fb/README.md) を参照してください。
