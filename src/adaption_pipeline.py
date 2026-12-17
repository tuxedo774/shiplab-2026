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
import sys
from pathlib import Path

from PIL import Image

from prompting import BLUEPRINT, draft_completion, make_prompt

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
    merged = DATA / "train.jsonl"
    c.datasets.download(base, file_format="jsonl").write_to_file(DATA / "invented.jsonl")
    n, n_own = 0, 0
    with merged.open("w", encoding="utf-8") as g:
        # 自分の検出結果から作った解説（本番と同じ形）は少ないので、own_repeat 回くり返して重みを上げる
        for path, rep in ((DATA / "invented.jsonl", 1), (DATA / "text_own.jsonl", a.own_repeat)):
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
                    n_own += rep if path.name == "text_own.jsonl" else 0
    print(f"学習データ {n} 行（うち自分の検出結果から {n_own} 行）、モデル: {a.model or '自動'}")
    if not a.go:
        print("学習はクレジットを多く使うので、--go を付けたときだけ始めます。"); return
    up = c.datasets.upload_file(merged, name="sat-change-train-v2", processing_mode="raw",
                                column_mapping={"prompt": "prompt", "completion": "completion"})
    train_id = show(up).get("dataset_id")
    c.datasets.wait_for_completion(train_id)
    run = c.autoscientist.create(dataset_id=train_id, training_method="instruction",
                                 **({"model": a.model} if a.model else {}),
                                 **({"max_iterations": a.max_iter} if a.max_iter else {}))
    d = show(run)
    # 1回目の記録は残しておく（比較用）
    s.setdefault("history", []).append({"train_dataset_id": s.get("train_dataset_id"),
                                        "experiment_id": s.get("experiment_id")})
    s["train_dataset_id"], s["experiment_id"] = train_id, d["id"]; save_state(s)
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
    x = sub.add_parser("translate"); x.add_argument("--langs", default="en,zh,ko"); x.add_argument("--rate", type=float, default=0.3); x.add_argument("--go", action="store_true")
    x = sub.add_parser("train"); x.add_argument("--model", default=""); x.add_argument("--go", action="store_true")
    x.add_argument("--ja-only", action="store_true", help="英訳を混ぜず日本語だけで学習")
    x.add_argument("--own-repeat", type=int, default=3, help="自分の検出結果の行を何回くり返すか")
    x.add_argument("--max-iter", type=int, default=0, help="AutoScientist の最大回数（0なら既定）")
    x = sub.add_parser("quick"); x.add_argument("--rows", type=int, default=1500); x.add_argument("--langs", default="en"); x.add_argument("--rate", type=float, default=0.3); x.add_argument("--model", default=""); x.add_argument("--go", action="store_true")
    sub.add_parser("status"); sub.add_parser("download-model"); sub.add_parser("models")
    a = p.parse_args()
    {"invent": cmd_invent, "records": cmd_records, "adapt-own": cmd_adapt_own, "translate": cmd_translate,
     "train": cmd_train, "quick": cmd_quick, "status": cmd_status, "download-model": cmd_download_model, "models": cmd_models}[a.cmd](a)
