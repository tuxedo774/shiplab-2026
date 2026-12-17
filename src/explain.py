"""見つけた変化ごとに、AIに解説文を書かせる。デモでは「学習前」と「Adaptionで学習後」を並べる。

使い方:
  python src/explain.py kikuyo --base <モデルID>                 学習前（Adaptionのホスト済みモデル）
  python src/explain.py kikuyo --trained-url http://localhost:1234/v1 --trained-model sat-change
                                                                  学習後（手元で動かしたモデル。OpenAI互換のURL）
  python src/explain.py kikuyo --offline                          APIなしで、たたき台の文だけ入れる（画面の確認用）
モデルIDの一覧:  python -c "from adaption import Adaption; print(Adaption().models.list())"
出力: data/<aoi>/explanations.json
"""
import argparse
import json
from pathlib import Path

import requests

from aoi import AOIS
from prompting import SYSTEM, draft_completion, make_prompt

DATA = Path(__file__).resolve().parent.parent / "data"


def ask_adaption(model, prompt):
    from adaption import Adaption
    r = Adaption().chat.completions.create(
        model=model, max_tokens=300, temperature=0.3,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
    return r.choices[0].message.content.strip()


def ask_openai_compatible(url, model, prompt):
    r = requests.post(url.rstrip("/") + "/chat/completions", timeout=120, json={
        "model": model, "max_tokens": 300, "temperature": 0.3,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("aoi")
    p.add_argument("--base", default="")
    p.add_argument("--trained-url", default="")
    p.add_argument("--trained-model", default="sat-change")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--top", type=int, default=12, help="面積の大きい順に何か所まで")
    a = p.parse_args()

    d = DATA / a.aoi
    out_path = d / "explanations.json"
    old = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    place = AOIS.get(a.aoi, {}).get("name", a.aoi)
    out = {}
    for ch in json.loads((d / "changes.json").read_text(encoding="utf-8"))[: a.top]:
        prompt = make_prompt(ch, place)
        # 検出をやり直すと同じIDでも中身が変わるので、種類と面積が同じときだけ前の説明を使う
        key = [ch["type"], ch["area_m2"]]
        e = old.get(ch["id"], {}) if old.get(ch["id"], {}).get("key") == key else {}
        e["key"] = key
        out[ch["id"] ] = e
        if a.offline:
            e.setdefault("base", draft_completion(ch))
        if a.base:
            e["base"] = ask_adaption(a.base, prompt)
        if a.trained_url:
            e["trained"] = ask_openai_compatible(a.trained_url, a.trained_model, prompt)
        print(ch["id"], "OK")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
