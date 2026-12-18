"""CVの結果をAIへの質問文にする部分。学習データと本番で同じ形を使う。"""
import json

SYSTEM = ("あなたは衛星画像の解説者です。2020年と2026年の衛星画像の比較結果を受け取り、"
          "一般の人向けに日本語で2〜3文で説明します。面積と年は必ず入れ、"
          "画像から確実に言えないことは「〜の可能性があります」と書きます。")

BLUEPRINT = ("一般の人向けに、やさしい日本語で2〜3文。面積（ha か m²）と年（2020→2026）を必ず入れる。"
             "分光指数の名前（NDVIなど）はそのまま出さず、「緑の量」「建物らしさ」「水らしさ」と言い換える。"
             "確実でないことは断定しない。")


def record_key(ch):
    """判定の記録・解説を、候補と照合するための鍵。
    面積は補正前（メルカトル上）の値を使う。補正で area_m2 が変わっても、これまでの記録をそのまま使えるように"""
    return [ch["type"], ch.get("area_m2_mercator", ch["area_m2"])]


def make_prompt(ch, place_name=""):
    fea = {
        "場所": place_name or f"緯度{ch['lat']} 経度{ch['lon']}",
        "変化の種類（CVの判定）": ch["type"],
        "面積_m2": ch["area_m2"],
        "撮影日": [ch["before_date"], ch["after_date"]],
        "指標（前→後）": {
            "緑の量": ch["indices_before_after"]["ndvi"],
            "建物らしさ": ch["indices_before_after"]["ndbi"],
            "水らしさ": ch["indices_before_after"]["mndwi"],
            "明るさ": ch["indices_before_after"]["bright"],
        },
    }
    # 画像AI（Gemma 4 など）で前後の画像を確かめたときの所見。学習データと本番で同じく入れる
    if ch.get("vlm", {}).get("reason"):
        fea["画像で確かめた結果"] = ch["vlm"]["reason"]
    return "次の変化を説明してください。\n" + json.dumps(fea, ensure_ascii=False)


def draft_completion(ch):
    """学習用のたたき台（Adaptionで質を上げる前の文）。わざと素朴にしている。"""
    ha = ch["area_m2"] / 10000
    size = f"約{ha:.1f}ha" if ha >= 1 else f"約{ch['area_m2']:,}m²"
    return f"2020年から2026年のあいだに、{size}の範囲で「{ch['type']}」という変化がありました。"
