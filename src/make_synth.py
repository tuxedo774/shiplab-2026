"""学習用に、本番（explain.py）と同じ形の質問文をたくさん作る。答えはたたき台だけで、Adaption で書き直してもらう。

本物の検出結果は74件しかないので、種類・面積・指標の組み合わせを、本物の候補の分布と
detect_change.py のルールに矛盾しない範囲で作る。場所は日本の実在の市区町村だが、
そこで実際に起きた変化ではない（指標も架空）。

使い方: python src/make_synth.py [--rows 2400] [--seed 7]
出力:   data/synth_src.jsonl（prompt / completion の2列）
"""
import argparse
import datetime as dt
import json
import math
import random
from pathlib import Path

from detect_change import CLASSES
from prompting import draft_completion, make_prompt

DATA = Path(__file__).resolve().parent.parent / "data"

# 場所（実在の市区町村）。カッコ書きは土地の様子だけで、変化の原因は書かない
PLACES = [
    "北海道千歳市", "北海道苫小牧市", "北海道帯広市", "青森県六ヶ所村", "岩手県北上市", "宮城県大衡村", "宮城県名取市",
    "秋田県秋田市", "山形県天童市", "福島県南相馬市", "福島県郡山市", "茨城県つくば市", "茨城県神栖市", "茨城県古河市",
    "栃木県宇都宮市", "群馬県太田市", "埼玉県川越市", "埼玉県久喜市", "千葉県市原市", "千葉県印西市", "千葉県木更津市",
    "東京都江東区", "東京都昭島市", "神奈川県相模原市", "神奈川県海老名市", "神奈川県横浜市金沢区", "新潟県新潟市",
    "富山県富山市", "石川県白山市", "福井県敦賀市", "山梨県北杜市", "長野県佐久市", "岐阜県各務原市", "静岡県浜松市",
    "静岡県御前崎市", "愛知県豊田市", "愛知県常滑市", "三重県四日市市", "三重県桑名市", "滋賀県甲賀市", "京都府木津川市",
    "大阪府堺市", "大阪府茨木市", "兵庫県姫路市", "兵庫県神戸市西区", "奈良県大和郡山市", "和歌山県和歌山市",
    "鳥取県米子市", "島根県松江市", "岡山県倉敷市", "広島県東広島市", "山口県周南市", "徳島県阿南市", "香川県坂出市",
    "愛媛県西条市", "高知県南国市", "福岡県北九州市", "福岡県糸島市", "佐賀県鳥栖市", "長崎県佐世保市", "熊本県合志市",
    "熊本県大津町", "大分県大分市", "宮崎県都城市", "鹿児島県霧島市", "沖縄県うるま市", "沖縄県糸満市",
]
SCENES = ["郊外の農地", "臨海部", "工業団地", "住宅地のはずれ", "丘陵地", "空港の近く", "川沿い", "山あいの盆地"]

# 種類ごとの割合・面積（m²、地上）・指標（前→後）の範囲。本物の候補（晴海・夢洲・菊陽の165件）と
# detect_change.py の分類ルールに合わせた。本物にほとんど無い種類は、ルールから考えた範囲
SPEC = {
    1: dict(w=0.34, area=(12000, 7000, 450000), ndvi=((0.5, 0.88), (0.02, 0.42)), ndbi=((-0.55, -0.08), (-0.1, 0.38)),
            mndwi=((-0.58, -0.3), (-0.67, -0.14)), bright=((0.03, 0.07), (0.04, 0.19))),
    2: dict(w=0.24, area=(4000, 2000, 40000), ndvi=((0.0, 0.5), (0.0, 0.45)), ndbi=((-0.4, 0.1), (0.05, 0.47)),
            mndwi=((-0.5, -0.1), (-0.62, -0.2)), bright=((0.05, 0.25), (0.06, 0.2))),
    3: dict(w=0.08, area=(6000, 2000, 200000), ndvi=((-0.5, -0.05), (0.0, 0.6)), ndbi=((-0.2, 0.0), (0.0, 0.35)),
            mndwi=((0.25, 0.7), (-0.55, -0.1)), bright=((0.01, 0.06), (0.05, 0.2))),
    4: dict(w=0.06, area=(6000, 2000, 200000), ndvi=((0.0, 0.6), (-0.5, -0.05)), ndbi=((0.0, 0.3), (-0.3, -0.05)),
            mndwi=((-0.55, -0.1), (0.25, 0.7)), bright=((0.05, 0.2), (0.01, 0.08))),
    5: dict(w=0.10, area=(5000, 2000, 60000), ndvi=((0.0, 0.3), (0.05, 0.35)), ndbi=((0.05, 0.4), (-0.3, 0.05)),
            mndwi=((-0.4, -0.1), (-0.45, -0.15)), bright=((0.08, 0.2), (0.1, 0.3))),
    6: dict(w=0.10, area=(15000, 7000, 300000), ndvi=((0.3, 0.8), (0.0, 0.2)), ndbi=((-0.4, -0.05), (-0.1, 0.15)),
            mndwi=((-0.55, -0.3), (-0.4, -0.1)), bright=((0.04, 0.08), (0.01, 0.05))),
    7: dict(w=0.08, area=(9000, 7000, 80000), ndvi=((0.0, 0.25), (0.5, 0.8)), ndbi=((-0.1, 0.15), (-0.45, -0.1)),
            mndwi=((-0.3, -0.05), (-0.5, -0.3)), bright=((0.1, 0.2), (0.04, 0.08))),
}
# 画像AIの確認結果の言い方（本物の Gemma 4 の理由に似せる）。種類ごと
REASONS = {
    1: ["緑色の植生が消失し、白・灰色の舗装地や建物に変化しているため。", "森林や草地がなくなり、茶色の造成地と建物に変わっているため。",
        "緑地だった場所に、大きな屋根の建物と舗装が新しくできているため。"],
    2: ["空き地だった場所に、白い屋根の建物が新設されているため。", "土の地面が舗装され、建物が並ぶようになっているため。",
        "以前はなかった大きな建物と駐車場が見えるため。"],
    3: ["水面だった場所が、土や舗装の陸地に変わっているため。", "海の一部が埋め立てられ、平らな造成地になっているため。"],
    4: ["陸地だった場所が水に覆われているため。", "土地の一部が水面に変わり、池や調整池のように見えるため。"],
    5: ["建物の屋根が消え、土の更地になっているため。", "建物と舗装がなくなり、平らな空き地に変わっているため。"],
    6: ["緑地が、規則正しく並んだ暗い色の面に変わっているため。", "農地だった場所に、暗い色のパネルのようなものが並んでいるため。"],
    7: ["裸地だった場所が緑色の植生に覆われているため。", "更地だった場所に草や木が育ち、緑が増えているため。"],
}


def rand_area(rng, median, lo, hi):
    v = math.exp(rng.gauss(math.log(median), 0.8))
    return int(round(min(hi, max(lo, v)), -2))


def rand_date(rng, y):
    d0 = dt.date(y, 10, 1)
    return (d0 + dt.timedelta(days=rng.randint(0, 70))).isoformat()


def make_row(rng):
    c = rng.choices(list(SPEC), weights=[s["w"] for s in SPEC.values()])[0]
    s = SPEC[c]
    ind = {k: [round(rng.uniform(*s[k][0]), 3), round(rng.uniform(*s[k][1]), 3)] for k in ("ndvi", "ndbi", "mndwi", "bright")}
    ch = {"type": CLASSES[c][0], "area_m2": rand_area(rng, *s["area"]), "lat": 0, "lon": 0,
          "before_date": rand_date(rng, 2020), "after_date": rand_date(rng, 2026), "indices_before_after": ind}
    if rng.random() < 0.75:  # 本番の候補には、画像AIで確かめた結果が付いている
        ch["vlm"] = {"reason": rng.choice(REASONS[c])}
    place = rng.choice(PLACES)
    if rng.random() < 0.4:
        place += f"（{rng.choice(SCENES)}）"
    return {"prompt": make_prompt(ch, place), "completion": draft_completion(ch)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=2400)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    rng = random.Random(a.seed)
    rows, seen = [], set()
    while len(rows) < a.rows:
        r = make_row(rng)
        if r["prompt"] not in seen:
            seen.add(r["prompt"]); rows.append(r)
    out = DATA / "synth_src.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} 行を {out} に書きました")


if __name__ == "__main__":
    main()
