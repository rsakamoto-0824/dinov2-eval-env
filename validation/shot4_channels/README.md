# ショット4点計測での比較：マークごとにチャネルを分ける場合と分けない場合

重ね合わせの面内傾向の **グループ分け** と **異常傾向の検知** を目的に、
1 Shot あたり 4 点（4 マーク）を計測した合成 Wafer で、DINOv2 に入れる画像の作り方を 3 通り比べた検証です。

| 画像化 | 中身 | 1 Wafer あたりの画像 |
|---|---|---|
| A まとめる | 全マークの点を 1 枚の Wafer Map にする（従来の Notebook と同じ） | 1 枚 |
| B マークごと | マーク番号ごとに 1 枚ずつの Wafer Map にする（チャネルを分ける） | 4 枚 |
| C Shot成分に分解 | Shot ごとに 4 点へ 1 次の式を当てはめ、Shot 中心のずれと Shot 内の倍率・回転に分ける | 2 枚 |

合成 Wafer は「Wafer 成分（Zernike 10〜16 モードの混合）＋ Shot 成分（Shot 内の倍率・回転など）＋ ホワイトノイズ」です。
正常な Wafer は 8 グループ（Wafer 成分の形 4 種 × Shot 成分の形 2 種）で、異常は Wafer 面の傾向 5 種と Shot 内（マーク間）にしか出ない傾向 3 種です。

- 結果のまとめ: [report/ショット4点チャネル比較レポート.html](report/ショット4点チャネル比較レポート.html)
- 正解表: `results/answer_key.csv`（Wafer ごとのグループ、異常の種類と形、Zernike 係数、各成分の大きさ）

## 実行方法

リポジトリの `.venv` を使い、このフォルダで順に実行します（乱数は固定）。

```bash
../../.venv/bin/python s1_generate.py   # 合成データ・正解表・画像化の例（約5秒）
../../.venv/bin/python s2_extract.py    # 3通りの画像化 × 平滑化 σ0・σ8 の DINOv2 特徴量（Mac の MPS で約25分）
../../.venv/bin/python s3_evaluate.py   # グループ分けと異常検知の評価、図と表
```

## 注意事項

- 計測レイアウト・Zernike・画像化の部品は `../zernike_synthetic/common.py`、Wafer 面の異常の形は `../zernike_mixed/mixed_common.py` を使います。
- 中間ファイルは `work/` に保存され、Git には登録しません。
- 使うのは合成データだけです。実データは使っていません。
- 設定は `shot4_common.py` の `Shot4Config` にまとめています。
