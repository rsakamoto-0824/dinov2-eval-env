# プロセス起因のグループ分けと FB の模擬検証

露光機ごとの傾向に、成膜・熱処理チャンバーによる Wafer 歪みが重なる量産を模擬し、
**成膜×熱処理チャンバーの組み合わせを、人が指定した数のグループにまとめて FB したときの OVL 改善量を、手法ごとに比べた**検証です。
露光機ではグループを必ず分けます。同じ装置のチャンバー間で歪みが回転・反転して出る場合を含めています。

- 結果のまとめ: [report/プロセス起因グループ分けFB検証レポート.html](report/プロセス起因グループ分けFB検証レポート.html)
- グループ数×手法ごとの改善量: `results/improvement_curves.csv`、回転・反転したチャンバーの近さ: `results/rotation_pairs.csv`、学習用の計測枚数を減らした検討: `results/learning_size_study.csv`

## 模擬の概要

- 工程: 成膜チャンバー（D1-C1〜C3、D2-C1・C2）→ 熱処理チャンバー（H1-C1・C2、H2-C1・C2）→ 露光機（E1〜E3）。成膜×熱処理は 20 通り
- チャンバー間の違い: D1-C2 は D1-C1 の 180° 回転、D2-C2 は D2-C1 の左右反転、H1-C2 は H1-C1 の 90° 回転、ほかはほぼ同じ。真に違うグループは 12 個（模擬の中でだけ分かる正解）
- 学習期間 360 Lot（2,880 枚を計測）でグループ分けを決め、量産期間 1,200 Lot（30,000 枚）で FB を回して OVL を評価
- FB で補正できる項: Wafer 面の Zernike Z1〜Z16 ＋ Shot 内の 1 次の項。補正値は露光機×グループごとに持ち、Lot ごとに 2 枚を計測して更新
- グループ分けの手法（グループ数 G=1〜20 を指定）: FB 係数で 階層（Ward・平均・最遠）、k-means、スペクトラル、入れ替えで最適化、決定木（通過チャンバー）、工程ごとにまとめて掛け合わせ。DINOv2 特徴量（画像化 A・B・C）で 階層（Ward）。参考に、装置だけで分けた 4 グループ

## 実行方法

リポジトリの `.venv` を使い、このフォルダで順に実行します（乱数は固定）。

```bash
../../.venv/bin/python p1_generate.py   # Lot の並びとチャンバーごとの歪み（約10秒）
../../.venv/bin/python p2_extract.py    # 学習期間の計測の画像化と DINOv2 特徴量（Mac の MPS で約9分）
../../.venv/bin/python p3_evaluate.py   # グループ分け・FB の模擬・図と表（約1分）
```

## 注意事項

- 画像化は `../shot4_channels/shot4_common.py`、計測レイアウトと Zernike は `../zernike_synthetic/common.py` を使います。
- 中間ファイルは `work/` に保存され、Git には登録しません。
- 使うのは模擬データだけです。実データは使っていません。
- 設定は `pg_common.py` の `ProcessConfig` に、チャンバーの形と回転・反転は同じファイルの `DEPOSITION_CHAMBERS`・`ANNEAL_CHAMBERS`・`BASE_PATTERNS` にまとめています。
