# Zernike 合成 Wafer による検証

どの Zernike モードを組み合わせたかが分かっている合成 Wafer（1万枚・20クラス）を作り、
DINOv2-S/14-reg の特徴量 → UMAP → HDBSCAN で元の組み合わせをどこまで当てられるかを調べた検証です。

- 結果のまとめ: [report/合成データ検証レポート.html](report/合成データ検証レポート.html)
- 正解表: `results/answer_key.csv`（Wafer ごとのクラス・入れたモードと係数・ノイズ・SNR）、クラス一覧は `results/classes.json`

## 実行方法

リポジトリの `.venv` を使い、このフォルダで順に実行します（乱数は固定）。

```bash
../../.venv/bin/python step1_generate.py   # 合成データと正解表（約6秒）
../../.venv/bin/python step2_extract.py    # 画像化と DINOv2 特徴抽出（Mac の MPS で約9分）
../../.venv/bin/python step3_evaluate.py   # 抽出力・表現の比較・UMAP/HDBSCAN の総当たり（約14分）
../../.venv/bin/python step4_variants.py   # 平滑化と特徴量の取り方の比較（約55分）
../../.venv/bin/python step5_final.py      # 強い平滑化・最終条件・安定性（約25分）
../../.venv/bin/python step6_sign_flip.py  # 追加検証: 符号だけが違うモードを見分けられるか（約24分）
```

## 注意事項

- 中間ファイル（測定値・特徴量・UMAP の結果、約 1.7GB）は `work/` に保存され、Git には登録しません。
- 使うのは合成データだけです。実データは使っていません。
- 設定は `common.py` の `SynthConfig` にまとめています。
