# 量産想定の合成 Wafer による検証（多モード混合＋異常傾向）

全 Wafer に 16 モード（measX・measY × Fringe Z2〜Z9）のうち 10〜16 個をランダムな強さ・符号で混ぜ、
さらに Zernike では表せない異常傾向 6 種類（外周の跳ね・局所スポット・線状の傷・扇形の段差・Shot 内の傾向・渦）のどれか
（または異常なし）を重ねた合成 Wafer 1 万枚で、DINOv2-S/14-reg の特徴量を評価した検証です。

- 結果のまとめ: [report/量産想定検証レポート.html](report/量産想定検証レポート.html)
- 正解表: `results/answer_key.csv`（Wafer ごとの異常傾向の種類と形、16 モードの係数、ノイズの大きさ）

## 実行方法

リポジトリの `.venv` を使い、このフォルダで順に実行します（乱数は固定）。

```bash
../../.venv/bin/python m1_generate.py   # 合成データ・正解表・Zernike 残差（約10秒）
../../.venv/bin/python m2_extract.py    # 4通りの画像化と、層・トークンごとの DINOv2 特徴量（Mac の MPS で約21分）
../../.venv/bin/python m3_evaluate.py   # 読み出し・次元/場所ごとの反応・UMAP/HDBSCAN（約10分）
```

## 注意事項

- 画像化・Zernike・計測レイアウトは `../zernike_synthetic/common.py` を使います。
- 中間ファイル（約 1.4GB）は `work/` に保存され、Git には登録しません。
- 使うのは合成データだけです。実データは使っていません。
- 設定は `mixed_common.py` の `MixedConfig` にまとめています。
