"""ルールで見つけた変化の候補を、前後の画像ごと Gemini（VLM）に見せて確かめる。

ルール（detect_change.py）は見落としが少ない代わりに、畑の季節の違いや建物の影も拾う。
ここで候補を1つずつ画像で確かめ、誤検出を落とし、変化の種類を直す。

使い方:
  python src/verify_vlm.py kikuyo --dry-run     APIを使わず、Geminiに見せる画像だけ作る（data/<aoi>/vlm_inputs/）
  python src/verify_vlm.py kikuyo               判定して changes.json と overlay.png を更新する
  python src/verify_vlm.py kikuyo --top 40      面積の大きい順に40件だけ確かめる（残りはそのまま落とす）

Colab のオープンVLM（notebooks/verify_vlm_colab.ipynb）で判定するとき:
  python src/verify_vlm.py kikuyo --dry-run --log vlm_qwen.json
      画像に加えて vlm_inputs/jobs.json（プロンプト付きの判定リスト）を作る。これを Colab に渡す
  python src/verify_vlm.py kikuyo --apply-only --log vlm_qwen.json
      Colab が書いた vlm_qwen.json を、APIを使わずに changes.json と overlay.png へ反映する

APIキー: 環境変数 GEMINI_API_KEY（キーの値はコードにもログにも書かない）
順番:   detect_change.py → verify_vlm.py → explain.py → build_web.py
出力:   data/<aoi>/vlm.json（判定の記録。途中で止まっても、次はその続きから）
        data/<aoi>/changes_rule.json（ルールだけの結果。1回目に保存）
        data/<aoi>/changes.json（本物と判定されたものだけ）, overlay.png（描き直し）
"""
import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from detect_change import CLASSES
from prompting import record_key

DATA = Path(__file__).resolve().parent.parent / "data"
NAMES = [name for name, _ in CLASSES.values()]
FALSE = "誤検出"

PROMPT = """これは同じ場所を真上から撮った衛星画像（Sentinel-2、1画素10m）です。
左が {before}、右が {after} の画像で、赤い線で囲んだ所を、自動処理が「{rule}」（約{area}）と判定しました。
赤い線の内側が本当にそう変わったかを、画像を見て判定してください。

よくある誤検出:
- 畑・田んぼの作付けや収穫の時期の違い（区画の形が同じで、色だけ変わっている）
- 建物の影の向きや長さの違い、雲や雲の影
- 船やコンテナの出入り、水の濁り・波
- 2枚の位置が少しずれているだけ

答えは JSON で、次の形にしてください。
- real: 本当に土地の使われ方が変わっていれば true
- category: 次のどれか {choices}（real が false なら「{false}」）
- reason: 判定の理由を日本語で1文（40字以内）
- confidence: 0〜1 の確からしさ
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "real": {"type": "boolean"},
        "category": {"type": "string", "enum": NAMES + [FALSE]},
        "reason": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["real", "category", "reason", "confidence"],
}


def panel(rgb, idmap, rank, box, pad=12, size=320):
    """変化の周りを切り抜き、輪郭を赤で描いて拡大する。"""
    y1, x1, y2, x2 = box
    h, w = rgb.shape[:2]
    side = max(y2 - y1, x2 - x1) + 2 * pad  # 正方形にして、周りの様子も入れる
    cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
    t, l = max(0, cy - side // 2), max(0, cx - side // 2)
    b, r = min(h, t + side), min(w, l + side)
    img = rgb[t:b, l:r].astype(np.float32)
    img = np.clip(img * 1.4, 0, 255).astype(np.uint8)  # 衛星画像は暗いので少し明るく
    m = idmap[t:b, l:r] == rank
    edge = ndimage.binary_dilation(m) & ~m  # 外側に線を引き、変化した所そのものは隠さない
    scale = max(1, size // max(img.shape[:2]))
    big = Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)
    big = big.resize((size, size * big.height // big.width), Image.LANCZOS)
    e = Image.fromarray((edge * 255).astype(np.uint8)).resize(big.size, Image.NEAREST)
    red = Image.new("RGB", big.size, (255, 40, 40))
    big.paste(red, mask=e)
    return big


def compose(before, after, d_before, d_after):
    w, h = before.width + after.width + 10, max(before.height, after.height) + 24
    out = Image.new("RGB", (w, h), (255, 255, 255))
    out.paste(before, (0, 24))
    out.paste(after, (before.width + 10, 24))
    dr = ImageDraw.Draw(out)
    dr.text((4, 6), f"before {d_before}", fill=(0, 0, 0))
    dr.text((before.width + 14, 6), f"after {d_after}", fill=(0, 0, 0))
    return out


def ask_gemini(client, model, png, prompt, tries=6):
    from google.genai import types
    for k in range(tries):
        try:
            r = client.models.generate_content(
                model=model,
                contents=[types.Part.from_bytes(data=png, mime_type="image/png"), prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", response_schema=SCHEMA, temperature=0.1))
            return json.loads(r.text)
        except Exception as e:  # 回数制限（429）は待ってやり直す。1日の上限なら止める
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                if "per day" in msg.lower() or "PerDay" in msg:
                    raise SystemExit("Gemini の1日の上限に達しました。明日（太平洋時間0時以降）に同じコマンドで続きから回せます。")
                wait = 30 * (k + 1)
                print(f"  回数制限。{wait}秒待ちます")
                time.sleep(wait)
            elif k < 2:
                print(f"  エラー（{type(e).__name__}）。やり直します")
                time.sleep(5)
            else:
                raise
    raise SystemExit("回数制限が続いたので止めました。少し時間をおいて同じコマンドで続きから回せます。")


def redraw(d, changes, idmap):
    rgb = np.array(Image.open(d / "after.png"))
    overlay = (rgb * 0.55).astype(np.uint8)
    color = {name: col for name, col in CLASSES.values()}
    for ch in changes:
        overlay[idmap == ch["rank"]] = color[ch["type"]]
    Image.fromarray(overlay).save(d / "overlay.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("aoi")
    p.add_argument("--model", default="gemini-2.5-flash", help="例: gemini-2.5-flash-lite（安くて速い）")
    p.add_argument("--top", type=int, default=0, help="面積の大きい順に何件確かめるか（0=全部）")
    p.add_argument("--rpm", type=float, default=8, help="1分あたりの呼び出し回数の上限")
    p.add_argument("--min-conf", type=float, default=0.5, help="これより自信のない「誤検出」判定は採らない")
    p.add_argument("--dry-run", action="store_true", help="APIを呼ばず、見せる画像だけ作る")
    p.add_argument("--log", default="vlm.json", help="判定の記録ファイル名（Colab の結果は vlm_qwen.json）")
    p.add_argument("--apply-only", action="store_true", help="APIを呼ばず、記録済みの判定を反映するだけ")
    a = p.parse_args()

    d = DATA / a.aoi
    rule_path = d / "changes_rule.json"
    cur = json.loads((d / "changes.json").read_text(encoding="utf-8"))
    # detect_change.py をやり直したら changes.json は rank 付きでない新しい結果になる
    if not rule_path.exists() or any("vlm" not in c for c in cur):
        for rank, c in enumerate(cur, 1):
            c["rank"] = rank
        rule_path.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")
    rule = json.loads(rule_path.read_text(encoding="utf-8"))
    idmap = np.load(d / "idmap.npy")
    rgb_b = np.array(Image.open(d / "before.png"))
    rgb_a = np.array(Image.open(d / "after.png"))

    log_path = d / a.log
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    todo = rule[: a.top] if a.top else rule
    client = None
    jobs = []
    if a.apply_only:
        undone = [ch["id"] for ch in todo if log.get(ch["id"], {}).get("key") != record_key(ch)]
        if undone:
            sys.exit(f"{a.log} に判定のない候補が {len(undone)} 件あります（例: {undone[:3]}）。"
                     "Colab で続きを回してから、もう一度実行してください")
        todo_api = []
    else:
        todo_api = todo
    if not a.dry_run and not a.apply_only:
        if not os.environ.get("GEMINI_API_KEY"):
            sys.exit("環境変数 GEMINI_API_KEY がありません（README の手順を見てください）")
        from google import genai
        client = genai.Client()
    (d / "vlm_inputs").mkdir(exist_ok=True)

    for n, ch in enumerate(todo_api, 1):
        key = record_key(ch)
        if log.get(ch["id"], {}).get("key") == key:
            continue  # 判定済み
        img = compose(panel(rgb_b, idmap, ch["rank"], ch["box_px"]),
                      panel(rgb_a, idmap, ch["rank"], ch["box_px"]), ch["before_date"], ch["after_date"])
        buf = io.BytesIO()
        img.save(buf, "PNG")
        img.save(d / "vlm_inputs" / f"{ch['id']}.png")
        ha = ch["area_m2"] / 10000
        prompt = PROMPT.format(before=ch["before_date"][:4], after=ch["after_date"][:4], rule=ch["type"],
                               area=f"{ha:.1f}ha" if ha >= 1 else f"{ch['area_m2']:,}m²",
                               choices="、".join(NAMES), false=FALSE)
        if a.dry_run:
            jobs.append({"id": ch["id"], "image": f"{ch['id']}.png", "prompt": prompt, "key": key})
            continue
        t0 = time.time()
        ans = ask_gemini(client, a.model, buf.getvalue(), prompt)
        ans["key"], ans["model"] = key, a.model
        log[ch["id"]] = ans
        log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{n}/{len(todo)}] {ch['id']} {ch['type']} → {'本物' if ans['real'] else '誤検出'}"
              f"（{ans['category']}、{ans['confidence']:.2f}）{ans['reason']}")
        time.sleep(max(0.0, 60 / a.rpm - (time.time() - t0)))

    if a.dry_run:
        (d / "vlm_inputs" / "jobs.json").write_text(
            json.dumps({"aoi": a.aoi, "choices": NAMES + [FALSE], "false": FALSE, "jobs": jobs},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(jobs)} 件の画像と jobs.json を {d / 'vlm_inputs'} に作りました（APIは呼んでいません）")
        return

    kept, dropped = [], []
    for ch in todo:
        v = log.get(ch["id"])
        if not v:
            continue
        if not v["real"] and v["confidence"] >= a.min_conf:
            dropped.append(ch)
            continue
        ch = dict(ch)
        if v["real"] and v["category"] in NAMES and v["category"] != ch["type"]:
            ch["rule_type"] = ch["type"]
            ch["type"] = v["category"]
            ch["class"] = NAMES.index(v["category"]) + 1
        ch["vlm"] = {k: v[k] for k in ("real", "category", "reason", "confidence", "model")}
        kept.append(ch)
    (d / "changes.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")
    redraw(d, kept, idmap)
    # 画面（build_web.py）で「候補何件のうち誤検出何件」を出すための件数
    models = sorted({log[ch["id"]].get("model", "") for ch in todo if ch["id"] in log})
    (d / "vlm_summary.json").write_text(json.dumps(
        {"log": a.log, "models": models, "candidates": len(rule), "checked": len(todo),
         "real": len(kept), "false": len(dropped)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{a.aoi}: 候補 {len(rule)} 件 → 確かめた {len(todo)} 件のうち 本物 {len(kept)}・誤検出 {len(dropped)}")


if __name__ == "__main__":
    main()
