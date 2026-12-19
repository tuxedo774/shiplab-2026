# 2020 → 2026　地球、変わったところ

ShipLab Hackathon（テーマ「2026」）で作った試作です。
無料の衛星画像 Sentinel-2 で同じ場所の 2020 年秋と 2026 年秋を比べ、変わった場所を見つけて日本語で解説します。

## しくみ
1. **衛星画像を取る**（`src/fetch_s2.py`）
   雲の少ない日を自動で選び、両年を同じ 10m の格子にそろえます。季節の違いで誤検出しないよう、両年とも 10〜12 月の画像を使います。
2. **変化の候補を見つける**（`src/detect_change.py`）
   緑の量（NDVI）・建物らしさ（NDBI）・水らしさ（MNDWI）・明るさの前後差から、ルールで候補を出します。見落としを減らすため、候補は多めに出します。
3. **画像で確かめる**（`src/verify_vlm.py`、`notebooks/verify_vlm_colab.ipynb`）
   候補ごとに前後の画像を並べて画像AI（Gemma 4 31B-it、Colab の GPU で実行）に見せ、畑の作付けや色の違いだけの誤検出を落とします。
4. **解説AIを学習する**（`src/adaption_pipeline.py`）
   Adaption で日本語の解説データを作り、自分の検出結果から作った解説文を整え、AutoScientist で Qwen3.5-4B を LoRA で学習しました。
5. **解説を付けて画面にする**（`src/explain.py` → `src/build_web.py` → `web/index.html`）
   2020/2026 を線で見比べ、変化をクリックすると、画像AIの確認結果と解説が出ます。

## 結果

| 場所 | ルールの候補 | 画像AIで本物と判定 |
|---|---|---|
| 東京・晴海 | 4 件 | 0 件 |
| 大阪・夢洲 | 21 件 | 19 件 |
| 熊本・菊陽町 | 140 件 | 55 件 |

- 晴海の4件は、どれも区画の形の変化が見られないとして、誤検出と判定されました。
- 菊陽町では、畑の作付けによる色の変化を中心に85件を落としました。工場周辺の大きな造成（最大 約41.4 ha）は残っています。
- 判定は画像AIによるものです。地図データと照らし合わせた結果は次のとおりです。
  - **照合に使ったデータ:** OpenStreetMap の 2020年と2026年の状態(Overpass API で取得)
  - **対象:** 晴海の全候補4件、夢洲の本物19件、菊陽の本物の上位20件、計43件
  - **結果:** 43件のうち14件で、本物か誤検出かの参照ラベルを作れました。この14件では、画像AIの判定と11件(約79%)が一致しました。
  - 残る29件は、地図から判断できませんでした。3地点とも、国土地理院の空中写真には2020年以降のものがまだありません。
  - 参照ラベルは地図の描き直しも拾うため、正解そのものではありません。変化の種類は「〜の可能性」として扱ってください。
- **面積は地上の面積です。** 衛星画像は Web メルカトル（EPSG:3857）の10m格子にそろえているため、1画素は地上では10m四方より小さくなります（日本付近で約0.7倍）。`detect_change.py` で、候補ごとの緯度の cos² を掛けて補正しています。
  - 補正前の値は `area_m2_mercator` に残しています。判定の記録や解説との照合にだけ使っています。
  - 学習した解説AIの文は補正前の面積で書かれています。画面では、文中の面積を一覧の正しい値に置き換えて表示しています(元の文は書き換えていません)。
  - 候補の最小面積の足切りは、補正前の値のまま比べています（候補の顔ぶれを変えないため）。

### Adaption で学習した解説AI
- **元のモデル:** Qwen/Qwen3.5-2B(LoRA)
- **学習データ:** 約1,700行
  - Adaption で作った日本語の解説 1,500行
  - 自分の検出結果から作った解説 74件(3回くり返して入れた)
- **勝率:** 72.0%(目標70%)
  - Adaption が学習データから作ったテストで、元のモデルに勝った割合です。
- **これまでの勝率:**
  - gpt-oss-20b:49.8%
  - Qwen3.5-4B:60.2%
  - Qwen3.5-2B:72.0%
  - データが同じでも、小さいモデルの方が伸びました。
  - 生成データの答えを短く書き直すと、勝率は下がりました。
- **解説データの品質:** B → A(Adaption の評価)
- **学習前と学習後の比較:** 夢洲と菊陽の上位3件ずつで比べました(`notebooks/explain_compare.ipynb`)。
  - 学習前は、見出しや表のある長い文で、途中で切れました。
  - 学習後は、面積と年を入れた2〜3文になりました。
  - この6件の解説は、前のモデル(Qwen3.5-4B)が書いたものです。
  - 画面では、この6件だけ学習前と学習後を並べています。ほかは決まった形の文です。

## 動かし方（Windows / PowerShell の例）
```
pip install -r requirements.txt
python src/fetch_s2.py kikuyo          # 衛星画像を取る（APIキー不要）
python src/detect_change.py kikuyo     # 変化の候補を出す
python src/explain.py kikuyo --offline # 定型の解説を付ける（APIキー不要）
python src/build_web.py                # web/index.html をブラウザで開く
```
場所は `src/aoi.py`（kikuyo / yumeshima / harumi）で決めています。座標はおおよそです。

`web/` には3か所の結果が入っているので、`web/index.html` を開くだけで画面を見られます。

### 画像AIで確かめる
- **Colab で回す場合（今回の結果はこちら）**
  1. `python src/verify_vlm.py kikuyo --dry-run` で、判定用の画像と `jobs.json` を `data/kikuyo/vlm_inputs/` に作ります。
  2. それを Google ドライブの `shiplab_vlm/kikuyo/` に置き、`notebooks/verify_vlm_colab.ipynb` を GPU ランタイムで実行します。ノートブックの `MODE` は `'full'` に、`MODELS` は Gemma 4 だけにします。
  3. 結果の JSON を `data/kikuyo/` に置き、次を実行します。
     ```
     python src/verify_vlm.py kikuyo --apply-only --log vlm_gemma_4_31b_it.json
     ```
- **Gemini API で回す場合**
  - `python src/verify_vlm.py kikuyo` を実行します。
  - 環境変数 `GEMINI_API_KEY` が必要です。

### Adaption（クレジットを使います）
`--go` を付けないと見積もりだけで、クレジットは使いません。
```
python src/adaption_pipeline.py records                        # 自分の検出結果から学習データを作る
python src/adaption_pipeline.py adapt-own [--go]               # 解説文を整える
python src/adaption_pipeline.py train --ja-only --model Qwen/Qwen3.5-2B [--go]
python src/adaption_pipeline.py status                         # 勝率など → web/stats.json
python src/adaption_pipeline.py download-model                 # 学習済みアダプタ → models/
```
- 環境変数 `ADAPTION_API_KEY` が必要です。
- 進み具合は `data/adaption_state.json` に残ります。

## リポジトリに含めていないもの
- `data/`(衛星画像の配列、検出の中間データ、判定ログ、Adaption のID)
- `models/`(学習済みアダプタ、約100MB)

どちらも上の手順で作り直せます。

## データとモデル
- **衛星画像:** Contains modified Copernicus Sentinel data (2020, 2026).
  - Copernicus Sentinel-2(ESA)のデータを、Element84 の Earth Search(AWS Open Data)経由で取得しています。
  - `web/assets/` の画像はこのデータを加工したものです。
- **画像の確認:** Google Gemma 4 31B-it(Hugging Face `google/gemma-4-31B-it`)
- **解説AIの元モデル:** Qwen3.5-4B(Hugging Face `Qwen/Qwen3.5-4B`)
- **学習:** Adaption(データ生成・データ改善・AutoScientist)

各モデルの利用条件は、それぞれのモデルカードのライセンスに従います。
