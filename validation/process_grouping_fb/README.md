# プロセス起因のグループ分けと FB の模擬検証

露光機ごとの傾向に、成膜・熱処理による Wafer 歪みが重なる量産を模擬し、
**成膜×熱処理の組み合わせを自動でグループ分けして FB したときの OVL 改善量を、グループ数ごとに比べた**検証です。
露光機ではグループを必ず分け、それ以外のプロセス起因のグループ分けを自動で決めます。

- 結果のまとめ: [report/プロセス起因グループ分けFB検証レポート.html](report/プロセス起因グループ分けFB検証レポート.html)
- グループ数ごとの改善量: `results/improvement_curves.csv`、学習用の計測枚数を減らした検討: `results/learning_size_study.csv`

## 模擬の概要

- 工程: 成膜（D1〜D4）→ 熱処理（H1〜H3）→ 露光機（E1〜E3）。成膜×熱処理は 12 通り。真に違うグループは 6 個（模擬の中でだけ分かる正解）
- 学習期間 360 Lot（2,880 枚を計測）でグループ分けを決め、量産期間 720 Lot（18,000 枚）で FB を回して OVL を評価
- FB で補正できる項: Wafer 面の Zernike Z1〜Z16 ＋ Shot 内の 1 次の項。補正値は露光機×グループごとに持ち、Lot ごとに 2 枚を計測して更新
- グループ分けの方法: FB 係数または DINOv2 特徴量（画像化 A・B・C）を組み合わせごとに平均し、Ward 法でまとめる。Wafer 単位の UMAP＋HDBSCAN も比較

## 実行方法

リポジトリの `.venv` を使い、このフォルダで順に実行します（乱数は固定）。

```bash
../../.venv/bin/python p1_generate.py   # Lot の並びと装置ごとの歪み（約5秒）
../../.venv/bin/python p2_extract.py    # 学習期間の計測の画像化と DINOv2 特徴量（Mac の MPS で約9分）
../../.venv/bin/python p3_evaluate.py   # グループ分け・FB の模擬・図と表（約1分）
```

## 注意事項

- 画像化は `../shot4_channels/shot4_common.py`、計測レイアウトと Zernike は `../zernike_synthetic/common.py` を使います。
- 中間ファイルは `work/` に保存され、Git には登録しません。
- 使うのは模擬データだけです。実データは使っていません。
- 設定は `pg_common.py` の `ProcessConfig` に、装置ごとの歪みの形は同じファイルの `deposition_field`・`anneal_field` にまとめています。
