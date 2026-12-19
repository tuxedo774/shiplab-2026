"""Adaptionを最大限使って「衛星の変化を解説するAI」を作る。

どの手順も、まず --go なしで実行すると「見積もり（クレジット消費なし）」だけ出します。
本当に動かすときだけ --go を付けてください。進み具合は data/adaption_state.json に残ります。

  1. python src/adaption_pipeline.py invent   [--rows 1500] [--go]
       Invent a Dataset：衛星画像の変化を解説する日本語データを、ゼロから生成
  2. python src/adaption_pipeline.py records
       自分のCV結果（data/*/changes.json）から、画像つきの学習データ data/records.jsonl を作る
  3. python src/adaption_pipeline.py adapt-own [--go]
       Adaptive Data：前後の画像を見せながら、たたき台の解説文を良い文に作り直す＋品質評価
  4. python src/adaption_pipeline.py translate [--langs en,zh,ko] [--go]
       Translate：解説データを他言語にも広げる（海外の人にも説明できるAI）
  5. python src/adaption_pipeline.py train    [--go]
       AutoScientist：1〜4を合わせたデータで小型モデルを学習（勝率を目標まで自動で回す）
  6. python src/adaption_pipeline.py status
       今の状態・品質グレード・学習の勝率を表示し、web/stats.json に書き出す（デモ画面用）
  7. python src/adaption_pipeline.py download-model
       学習済みモデルを models/ にダウンロード（手元のPCで動かす用）

いちばん早い道（衛星画像を待たずに学習まで）:
  python src/adaption_pipeline.py quick          見積もりだけ
  python src/adaption_pipeline.py quick --go     生成→翻訳(英)→AutoScientist学習 を一気に
  自分の画像データ（3）は、あとで2回目の学習に足せます。

APIキーは環境変数 ADAPTION_API_KEY に入れてください。
"""
import argparse
import base64
import io
import json
import re
import sys
from pathlib import Path

from PIL import Image

from prompting import BLUEPRINT, BLUEPRINT_RICH, draft_completion, make_prompt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STATE = DATA / "adaption_state.json"

INVENT_PROMPT = (
    "衛星画像を2つの時点（例：2020年と2026年）で比べて見つかった土地の変化を、"
    "一般の人向けに日本語で2〜3文で解説するデータ。入力は変化の種類・面積・場所・緑や建物や水らしさの指標の前後の値、"
    "出力はその解説文。題材は、工場や住宅地の建設、埋め立て、森林の伐採、太陽光発電所、"
    "イベント会場の建設と撤去、災害の前後、農地の変化など、日本国内の例を中心に幅広く。"
)


def client():
    from adaption import Adaption  # 遅延import（records だけならSDKなしで動く）
    return Adaption()


def load_state():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save_state(s):
    DATA.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def show(obj):
    d = obj.model_dump() if hasattr(obj, "model_dump") else obj
    print(json.dumps(d, ensure_ascii=False, indent=1, default=str))
    return d


# ---------- 1. Invent ----------
def cmd_invent(a):
    c = client()
    r = c.datasets.invent(name="sat-change-ja-invented", rows=a.rows, dataset_prompt=INVENT_PROMPT,
                          training_type="instruction_dataset", estimate=not a.go)
    d = show(r)
    if a.go:
        s = load_state(); s["invent_id"] = d["id"]; save_state(s)
        c.datasets.wait_for_completion(d["id"])
        print("生成完了:", d["id"])
    else:
        print(f"\n見積もり: {d['estimated_credits']} クレジット（残り {d['available_credits']}）。実行は --go")


# ---------- 2. 自分のCV結果 → 画像つきデータ ----------
def side_by_side(before, after, size=192):
    ims = [Image.open(p).convert("RGB").resize((size, size)) for p in (before, after)]
    canvas = Image.new("RGB", (size * 2 + 8, size), "white")
    canvas.paste(ims[0], (0, 0)); canvas.paste(ims[1], (size + 8, 0))
    buf = io.BytesIO(); canvas.save(buf, "JPEG", quality=85)
    # Adaption の「埋め込み画像」の形（{bytes, path}）。生の base64 や data URI は画像と認められなかった
    return {"bytes": base64.b64encode(buf.getvalue()).decode(), "path": None}


def cmd_records(a):
    from aoi import AOIS
    rows = []
    for ch_file in sorted(DATA.glob("*/changes.json")):
        key = ch_file.parent.name
        place = AOIS.get(key, {}).get("name", key)
        for ch in json.loads(ch_file.read_text(encoding="utf-8")):
            crops = ch_file.parent / "crops"
            row = {"id": ch["id"], "prompt": make_prompt(ch, place), "completion": draft_completion(ch)}
            if a.with_image:  # Adaption が画像と認めないので、既定では付けない
                row["image"] = side_by_side(crops / f"{ch['id']}_before.png", crops / f"{ch['id']}_after.png")
            rows.append(row)
    out = DATA / "records.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} 行を {out} に書きました")


# ---------- 3. Adaptive Data（画像を見せて文を良くする） ----------
def cmd_adapt_own(a):
    c = client()
    s = load_state()
    if a.reupload and "own_id" in s:
        s.setdefault("old_own_ids", []).append(s.pop("own_id"))
    if "own_id" not in s:
        up = c.datasets.upload_file(DATA / "records.jsonl", name="sat-change-ja-own")
        s["own_id"] = show(up)["dataset_id"]
        save_state(s)
        c.datasets.wait_for_completion(s["own_id"])
    r = c.datasets.adapt(
        s["own_id"],
        # 画像列は JSONL ではどの形（base64 / data URI / {bytes,path}）でも画像と認められなかったので、
        # 文字だけで作り直す。画像の情報は prompt の「画像で確かめた結果」（Gemma 4 の所見）で入っている
        column_mapping={"prompt": "prompt", "completion": "completion"},
        brand_controls={"length": "concise", "hallucination_mitigation": True, "blueprint": BLUEPRINT},
        training_type="instruction_dataset",
        estimate=not a.go,
    )
    show(r)
    if not a.go:
        print("\n見積もりのみ。実行は --go"); return
    c.datasets.wait_for_completion(s["own_id"])
    # 画像つきデータはそのままでは学習に使えないので、良くなった文だけを取り出して text_own.jsonl にする
    raw = DATA / "own_adapted.jsonl"
    c.datasets.download(s["own_id"], file_format="jsonl").write_to_file(raw)
    with raw.open(encoding="utf-8") as f, (DATA / "text_own.jsonl").open("w", encoding="utf-8") as g:
        for line in f:
            row = json.loads(line)
            p = row.get("enhanced_prompt") or row.get("prompt")
            comp = row.get("enhanced_completion") or row.get("completion")
            if p and comp:
                g.write(json.dumps({"prompt": p, "completion": comp}, ensure_ascii=False) + "\n")
    print("良くなった解説文を data/text_own.jsonl に保存")


# ---------- 3b. 生成データも同じ方針で整え直す ----------
def cmd_adapt_invent(a):
    """生成データ（Invent）は質問文の形や書き方がばらばらなので、自分の解説と同じ方針（BLUEPRINT）で整え直す。

    生成データの enhanced_prompt / enhanced_completion 列をそのまま指定すると、結果の質問文が空になった。
    そこで、手元の生成データを prompt / completion の列にして新しいファイルとして上げ直し、
    自分の検出結果（adapt-own）と同じ形で整え直す。結果は data/text_invent.jsonl に保存する。
    """
    c = client()
    s = load_state()
    src = DATA / a.src
    up_file = DATA / "invent_src.jsonl"
    if "invent2_id" not in s:
        n = 0
        with open(src, encoding="utf-8") as f, open(up_file, "w", encoding="utf-8") as g:
            for line in f:
                row = json.loads(line)
                p, comp = row.get("enhanced_prompt") or row.get("prompt"), row.get("enhanced_completion") or row.get("completion")
                if p and comp:
                    g.write(json.dumps({"prompt": p, "completion": comp}, ensure_ascii=False) + "\n"); n += 1
        print(f"{src.name} から {n} 行を上げ直します")
        up = c.datasets.upload_file(up_file, name="sat-change-ja-invented-v2")
        s["invent2_id"] = show(up)["dataset_id"]
        save_state(s)
        c.datasets.wait_for_completion(s["invent2_id"])
    if a.fetch:
        # 整え直しは済んでいて（または Adaption 側で続いていて）、結果を受け取るだけのとき。クレジットは使わない
        st = c.datasets.get(s["invent2_id"]).model_dump()
        if st["status"] != "succeeded":
            sys.exit(f"まだ終わっていません（{st['status']}、{st.get('progress')}）")
    else:
        r = c.datasets.adapt(
            s["invent2_id"],
            column_mapping={"prompt": "prompt", "completion": "completion"},
            brand_controls={"length": "concise", "hallucination_mitigation": True, "blueprint": BLUEPRINT},
            training_type="instruction_dataset",
            estimate=not a.go,
        )
        show(r)
        if not a.go:
            print("\n見積もりのみ。実行は --go"); return
        c.datasets.wait_for_completion(s["invent2_id"], timeout=3 * 3600)
    raw = DATA / "invent_adapted.jsonl"
    c.datasets.download(s["invent2_id"], file_format="jsonl").write_to_file(raw)
    n = 0
    with raw.open(encoding="utf-8") as f, (DATA / "text_invent.jsonl").open("w", encoding="utf-8") as g:
        for line in f:
            row = json.loads(line)
            p = row.get("enhanced_prompt") or row.get("prompt")
            comp = row.get("enhanced_completion") or row.get("completion")
            if p and comp:
                g.write(json.dumps({"prompt": p, "completion": comp}, ensure_ascii=False) + "\n"); n += 1
    print(f"整え直した生成データ {n} 行を data/text_invent.jsonl に保存（質問文が空の行は捨てた）")


# ---------- 3c. 生成データの質問文を本番と同じ形にそろえ、質の低い行を外す（クレジットは使わない） ----------
NUM = r"(\d+(?:\.\d+)?)"
ARROW = r"\s*(?:→|\$\\rightarrow\$|から|->)\s*"


def _find(patterns, text):
    for p in patterns:
        m = re.search(p, text)
        if m:
            return m
    return None


def parse_invent_prompt(t):
    """生成データの質問文（形がばらばら）から、種類・面積・場所・指標を取り出す。取れなければ None。"""
    kind = _find([r"【変化の種類】\s*([^\n【、。]+)", r"変化の種類[：:]\s*([^\n、。]+)", r"変化の種類は[「『]([^」』]+)[」』]",
                  r"(?<![の])変化[：:]\s*([^\n、。]+)", r"[「『]([^」』]{2,30})[」』]による",
                  r"[「『]([^」』]{2,30})[」』](?:の|という)変化"], t)
    area = _find([r"約?\s*([\d,]+(?:\.\d+)?)\s*(万)?\s*(ヘクタール|ha|平方メートル|m²|㎡|平方キロメートル|km²)"], t)
    place = _find([r"【場所】\s*([^\n【、。]+)", r"場所[：:]\s*([^\n、。]+)"], t)
    if not place:
        place = re.search(r"((?:北海道|東京都|大阪府|京都府|\S{2,3}県)[^\s、。のにでは]{0,12})", t)
    ind = {}
    for key, pat in (("緑の量", r"緑[^\d\n]{0,12}?"), ("建物らしさ", r"建物[^\d\n]{0,12}?"), ("水らしさ", r"水[^\d\n]{0,12}?")):
        m = re.search(pat + NUM + ARROW + NUM, t)
        if m:
            ind[key] = [float(m.group(1)), float(m.group(2))]
            continue
        # 「水の指標は 0.05 でほぼ変わらず」のように、変わらない指標は数字が1つだけ
        m = re.search(pat + NUM + r"\s*(?:で|の|と)?\s*(?:ほぼ|ほとんど)?\s*(?:変化|変わら|横ばい|一定)", t)
        if m:
            ind[key] = [float(m.group(1)), float(m.group(1))]
    if not (kind and area and place and len(ind) == 3):
        return None
    v = float(area.group(1).replace(",", "")) * (10000 if area.group(2) else 1)
    unit = area.group(3)
    m2 = v * 10000 if unit in ("ヘクタール", "ha") else v * 1e6 if unit in ("平方キロメートル", "km²") else v
    return {"場所": place.group(1).strip(), "変化の種類（CVの判定）": kind.group(1).strip().strip("「」"),
            "面積_m2": round(m2), "指標（前→後）": ind}


def bad_completion(c):
    """解説の方針（指標の数字は言い換える、2〜3文）から外れた答え。"""
    if "→" in c or re.search(r"(?<![\d.])0\.\d{1,3}(?!\d)(?!\s*(?:ヘクタール|ha|平方|km|キロ))", c):
        return "指標の数字を読み上げている"
    if len(c) > 200 or c.count("。") > 3:
        return "長すぎる"
    if not (re.search(r"2020\s*年", c) and re.search(r"2026\s*年", c)):
        return "年が2020→2026でない"  # 本番は必ず2020年と2026年の比較
    return ""


def cmd_normalize_invent(a):
    src, dst = DATA / a.src, DATA / a.dst
    rows = [json.loads(l) for l in src.open(encoding="utf-8")]
    out, why = [], {}
    for r in rows:
        r = {"prompt": r.get("enhanced_prompt") or r.get("prompt"), "completion": r.get("enhanced_completion") or r.get("completion")}
        f = parse_invent_prompt(r["prompt"])
        if f is None:
            reason = "質問文から項目を取り出せない"
        else:
            # --keep-answers のときは、答えは一切外さない（質問文の形だけをそろえる実験）
            reason = "" if a.keep_answers else bad_completion(r["completion"])
        if reason:
            why[reason] = why.get(reason, 0) + 1
            continue
        out.append({"prompt": "次の変化を説明してください。\n" + json.dumps(f, ensure_ascii=False),
                    "completion": r["completion"]})
    with dst.open("w", encoding="utf-8") as g:
        for r in out:
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} 行 → {len(out)} 行を {dst.name} に保存。外した理由: {why}")


# ---------- 3d. 任意のファイルを上げて整え直す（学習データ作りの実験用） ----------
def cmd_adapt_file(a):
    """data/<file>（prompt / completion の2列）を上げ、方針（blueprint）と長さを指定して Adaption に書き直してもらう。

    --pairs を付けると、DPO 用の「良い答え／悪い答え」の組（preference_pairs）を作る。
    結果: 通常は data/text_<name>.jsonl、--pairs は Adaption 上のデータセットをそのまま train-dataset で学習に使う。
    """
    c = client()
    s = load_state()
    ds = s.setdefault("datasets", {})
    if a.name not in ds:
        up = c.datasets.upload_file(DATA / a.file, name=f"sat-change-{a.name}")
        ds[a.name] = {"dataset_id": show(up)["dataset_id"], "file": a.file, "pairs": a.pairs,
                      "blueprint": a.blueprint, "length": a.length}
        save_state(s)
        c.datasets.wait_for_completion(ds[a.name]["dataset_id"])
    did = ds[a.name]["dataset_id"]
    if a.fetch:
        st = c.datasets.get(did).model_dump()
        if st["status"] != "succeeded":
            sys.exit(f"まだ終わっていません（{st['status']}、{st.get('progress')}）")
    else:
        bp = {"rich": BLUEPRINT_RICH, "default": BLUEPRINT}[a.blueprint]
        r = c.datasets.adapt(
            did,
            column_mapping={"prompt": "prompt", "completion": "completion"},
            brand_controls={"length": a.length, "hallucination_mitigation": False, "blueprint": bp},
            training_type="preference_pairs" if a.pairs else "instruction_dataset",
            estimate=not a.go,
        )
        show(r)
        if not a.go:
            print("\n見積もりのみ。実行は --go"); return
        c.datasets.wait_for_completion(did, timeout=3 * 3600)
    raw = DATA / f"adapted_{a.name}.jsonl"
    c.datasets.download(did, file_format="jsonl").write_to_file(raw)
    rows = [json.loads(l) for l in raw.open(encoding="utf-8")]
    print("列:", list(rows[0].keys()) if rows else "なし", "行数:", len(rows))
    if a.pairs:
        print("組のデータは Adaption 上にあります。train-dataset --name", a.name, "で学習できます"); return
    n = 0
    with (DATA / f"text_{a.name}.jsonl").open("w", encoding="utf-8") as g:
        for row in rows:
            p = row.get("enhanced_prompt") or row.get("prompt")
            comp = row.get("enhanced_completion") or row.get("completion")
            if p and comp:
                g.write(json.dumps({"prompt": p, "completion": comp}, ensure_ascii=False) + "\n"); n += 1
    print(f"{n} 行を data/text_{a.name}.jsonl に保存（質問文が空の行は捨てた）")


def cmd_train_dataset(a):
    """Adaption 上にあるデータセット（adapt-file で作ったもの）で、そのまま学習する。DPO（alignment）用。"""
    c = client()
    s = load_state()
    did = s["datasets"][a.name]["dataset_id"]
    kw = dict(dataset_id=did, training_method=a.method)
    if a.model:
        kw["model"] = a.model
    if a.method == "alignment":
        kw["alignment_dpo_fraction"] = a.dpo_frac
    if a.aug_domain:
        kw["augmentation_domain_rows"] = a.aug_domain
    if not a.go:
        print("学習の設定:", kw, "（--go で開始）"); return
    d = show(c.autoscientist.create(**kw))
    s = load_state()
    s.setdefault("experiments", {})[a.label] = {"experiment_id": d["id"], "train_dataset_id": did, "model": a.model,
                                                "method": a.method, "dataset": a.name}
    save_state(s)
    print("学習を開始しました")


# ---------- 4. Translate ----------
def cmd_translate(a):
    c = client()
    s = load_state()
    src = s.get("invent_id")
    if not src:
        sys.exit("先に invent を --go で実行してください")
    r = c.datasets.translate(src, sample_rate=a.rate, languages=a.langs.split(","), estimate=not a.go)
    d = show(r)
    if a.go:
        s["translated_id"] = d["dataset_id"]; save_state(s)
        c.datasets.wait_for_completion(s["translated_id"])


# ---------- 5. AutoScientist ----------
def cmd_train(a):
    c = client()
    s = load_state()
    # 解説は日本語なので、英訳を混ぜない元の生成データを使う（1回目は英訳入りで勝率49.8%）
    base = s.get("invent_id") if a.ja_only else (s.get("translated_id") or s.get("invent_id"))
    if not base:
        sys.exit("先に invent（と translate）を実行してください")
    if not (DATA / "text_own.jsonl").exists():
        # 自分の画像データがまだ無いときは、生成データ（＋翻訳）でそのまま学習（いちばん早い道）
        if not a.go:
            print(f"学習データ: {base}（生成＋翻訳）。学習はクレジットを多く使うので --go を付けたときだけ始めます。"); return
        run = c.autoscientist.create(dataset_id=base, training_method="instruction",
                                     **({"model": a.model} if a.model else {}))
        d = show(run)
        s["train_dataset_id"], s["experiment_id"] = base, d["id"]; save_state(s)
        print("学習を開始しました。status で進み具合を見られます。"); return
    # 生成データ（＋翻訳）と、自分の画像から作った解説文をまとめて1つの学習データにする
    merged = DATA / (f"train_{a.label}.jsonl" if a.label else "train.jsonl")
    if a.own_only:
        inv = None  # 自分の検出結果だけで学習する実験
    elif a.invent_file:
        inv = DATA / a.invent_file  # 例: text_invent_norm.jsonl（質問文を本番の形にそろえたもの）
    elif (DATA / "text_invent.jsonl").exists():
        inv = DATA / "text_invent.jsonl"  # adapt-invent で整え直した生成データ
    else:
        c.datasets.download(base, file_format="jsonl").write_to_file(DATA / "invented.jsonl")
        inv = DATA / "invented.jsonl"
    print("生成データ:", inv.name if inv else "使わない")
    n, n_own = 0, 0
    with merged.open("w", encoding="utf-8") as g:
        # 自分の検出結果から作った解説（本番と同じ形）は少ないので、own_repeat 回くり返して重みを上げる
        for path, rep in ((inv, 1), (DATA / (a.own_file or "text_own.jsonl"), a.own_repeat)):
            if path is None:
                continue
            if not path.exists():
                continue
            for line in path.open(encoding="utf-8"):
                row = json.loads(line)
                if row.get("target_language", "original") != "original" and a.ja_only:
                    continue
                p = row.get("enhanced_prompt") or row.get("prompt")
                comp = row.get("enhanced_completion") or row.get("completion")
                if p and comp:
                    for _ in range(rep):
                        g.write(json.dumps({"prompt": p, "completion": comp}, ensure_ascii=False) + "\n"); n += 1
                    n_own += rep if path != inv else 0
    print(f"学習データ {n} 行（うち自分の検出結果から {n_own} 行）、モデル: {a.model or '自動'}")
    if not a.go:
        print("学習はクレジットを多く使うので、--go を付けたときだけ始めます。"); return
    up = c.datasets.upload_file(merged, name=f"sat-change-train-{a.label or 'v2'}", processing_mode="raw",
                                column_mapping={"prompt": "prompt", "completion": "completion"})
    train_id = show(up).get("dataset_id")
    c.datasets.wait_for_completion(train_id)
    run = c.autoscientist.create(dataset_id=train_id, training_method="instruction",
                                 **({"model": a.model} if a.model else {}),
                                 **({"max_iterations": a.max_iter} if a.max_iter else {}),
                                 **({"augmentation_domain_rows": a.aug_domain} if a.aug_domain else {}))
    d = show(run)
    s = load_state()  # 並行して動かした別の実験の記録を消さないよう、読み直してから書く
    if a.label:
        # 実験として記録するだけ。画面に出す学習（experiment_id）は、結果を比べてから select で決める
        s.setdefault("experiments", {})[a.label] = {"experiment_id": d["id"], "train_dataset_id": train_id,
                                                    "model": a.model, "rows": n, "own_rows": n_own,
                                                    "own_only": a.own_only, "max_iter": a.max_iter}
    else:
        s.setdefault("history", []).append({"train_dataset_id": s.get("train_dataset_id"),
                                            "experiment_id": s.get("experiment_id")})
        s["train_dataset_id"], s["experiment_id"] = train_id, d["id"]
    save_state(s)
    print("学習を開始しました。status で進み具合を見られます。")


# ---------- 6. 状態とデモ用の数字 ----------
def cmd_status(a):
    c = client()
    s = load_state()
    stats = {}
    for key in ("invent_id", "own_id", "translated_id"):
        if key in s:
            try:
                ev = show(c.datasets.get_evaluation(s[key]))
                stats[key] = ev.get("quality")
            except Exception as e:  # 評価がまだのとき
                print(key, "評価まだ:", e)
    if "experiment_id" in s:
        run = show(c.autoscientist.get(s["experiment_id"]))
        stats["autoscientist"] = {k: run.get(k) for k in
                                  ("status", "model", "best_win_rate", "target_win_rate",
                                   "iterations_completed", "max_iterations")}
    (ROOT / "web" / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1, default=str),
                                             encoding="utf-8")
    print("web/stats.json を更新しました")


def cmd_experiments(a):
    """train --label で始めた実験の進み具合と勝率を一覧にする（読むだけ）。"""
    c = client()
    s = load_state()
    for label, e in s.get("experiments", {}).items():
        r = c.autoscientist.get(e["experiment_id"]).model_dump()
        print(f"{label}: {r.get('model')} 行数{e.get('rows')}（自分{e.get('own_rows')}） {r.get('status')} "
              f"試行{r.get('iterations_completed')}/{r.get('max_iterations')} 勝率{r.get('best_win_rate')} "
              f"目標{r.get('target_win_rate')} {e['experiment_id']}")


def cmd_download_model(a):
    c = client()
    s = load_state()
    out = ROOT / "models"; out.mkdir(exist_ok=True)
    c.autoscientist.download(s["experiment_id"]).write_to_file(out / "sat-change-model.tar.gz")
    print("models/sat-change-model.tar.gz に保存")


def cmd_quick(a):
    """衛星画像を待たずに、生成→翻訳→学習を一気に進める。--go なしは見積もりだけ。"""
    c = client()
    est = c.datasets.invent(name="sat-change-ja-invented", rows=a.rows, dataset_prompt=INVENT_PROMPT,
                            training_type="instruction_dataset", estimate=True)
    print(f"生成 {a.rows} 行の見積もり: {est.estimated_credits} クレジット（残り {est.available_credits}）")
    print("翻訳は生成後に見積もれます。学習のクレジットは実行時に決まります。")
    if not a.go:
        print("実行は --go"); return
    s = load_state()
    if "invent_id" not in s:
        r = c.datasets.invent(name="sat-change-ja-invented", rows=a.rows, dataset_prompt=INVENT_PROMPT,
                              training_type="instruction_dataset", idempotency_key="sat-change-invent-v1")
        s["invent_id"] = r.id; save_state(s)
    print("生成中…"); c.datasets.wait_for_completion(s["invent_id"])
    if "translated_id" not in s and a.langs:
        r = c.datasets.translate(s["invent_id"], sample_rate=a.rate, languages=a.langs.split(","),
                                 idempotency_key="sat-change-translate-v1")
        s["translated_id"] = r.dataset_id; save_state(s)
        print("翻訳中…"); c.datasets.wait_for_completion(s["translated_id"])
    a.model = a.model or ""
    cmd_train(a)


def cmd_models(a):
    c = client()
    show(c.autoscientist.list_models())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("invent"); x.add_argument("--rows", type=int, default=1500); x.add_argument("--go", action="store_true")
    x = sub.add_parser("records"); x.add_argument("--with-image", action="store_true")
    x = sub.add_parser("adapt-own"); x.add_argument("--go", action="store_true")
    x.add_argument("--reupload", action="store_true", help="records.jsonl を作り直したときに上げ直す")
    x = sub.add_parser("adapt-invent"); x.add_argument("--go", action="store_true")
    x.add_argument("--src", default="adaption_v2_backup/invented.jsonl", help="上げ直す生成データ（data/ からの相対パス）")
    x.add_argument("--fetch", action="store_true", help="整え直しを始めず、終わった結果を受け取るだけ（クレジットを使わない）")
    x = sub.add_parser("translate"); x.add_argument("--langs", default="en,zh,ko"); x.add_argument("--rate", type=float, default=0.3); x.add_argument("--go", action="store_true")
    x = sub.add_parser("train"); x.add_argument("--model", default=""); x.add_argument("--go", action="store_true")
    x.add_argument("--ja-only", action="store_true", help="英訳を混ぜず日本語だけで学習")
    x.add_argument("--own-repeat", type=int, default=3, help="自分の検出結果の行を何回くり返すか")
    x.add_argument("--max-iter", type=int, default=0, help="AutoScientist の最大回数（0なら既定）")
    x.add_argument("--own-only", action="store_true", help="生成データを使わず、自分の検出結果だけで学習")
    x.add_argument("--invent-file", default="", help="使う生成データのファイル（data/ からの相対パス）")
    x.add_argument("--own-file", default="", help="自分の検出結果の解説のファイル（既定 text_own.jsonl）")
    x.add_argument("--aug-domain", type=int, default=0, help="AutoScientist に足してもらう合成データの行数（クレジットを使う）")
    x.add_argument("--label", default="", help="実験の名前（例: E1）。付けると experiments に記録し、画面の数字は変えない")
    x = sub.add_parser("adapt-file"); x.add_argument("--file", required=True); x.add_argument("--name", required=True)
    x.add_argument("--blueprint", default="rich", choices=["rich", "default"])
    x.add_argument("--length", default="detailed", choices=["minimal", "concise", "detailed", "extensive"])
    x.add_argument("--pairs", action="store_true"); x.add_argument("--go", action="store_true"); x.add_argument("--fetch", action="store_true")
    x = sub.add_parser("train-dataset"); x.add_argument("--name", required=True); x.add_argument("--label", required=True)
    x.add_argument("--model", default=""); x.add_argument("--method", default="instruction", choices=["instruction", "alignment"])
    x.add_argument("--dpo-frac", type=float, default=0.5); x.add_argument("--aug-domain", type=int, default=0)
    x.add_argument("--go", action="store_true")
    x = sub.add_parser("quick"); x.add_argument("--rows", type=int, default=1500); x.add_argument("--langs", default="en"); x.add_argument("--rate", type=float, default=0.3); x.add_argument("--model", default=""); x.add_argument("--go", action="store_true")
    sub.add_parser("status"); sub.add_parser("download-model"); sub.add_parser("models"); sub.add_parser("experiments")
    x = sub.add_parser("normalize-invent"); x.add_argument("--src", default="text_invent.jsonl")
    x.add_argument("--dst", default="text_invent_norm.jsonl")
    x.add_argument("--keep-answers", action="store_true", help="答えの質で行を外さない（質問文の形だけそろえる）")
    a = p.parse_args()
    {"invent": cmd_invent, "records": cmd_records, "adapt-own": cmd_adapt_own, "adapt-invent": cmd_adapt_invent, "translate": cmd_translate,
     "train": cmd_train, "quick": cmd_quick, "status": cmd_status, "download-model": cmd_download_model, "models": cmd_models,
     "experiments": cmd_experiments, "normalize-invent": cmd_normalize_invent,
     "adapt-file": cmd_adapt_file, "train-dataset": cmd_train_dataset}[a.cmd](a)
