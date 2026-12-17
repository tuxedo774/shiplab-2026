"""data/ の結果を web/ にまとめ、ブラウザで開くだけで見られるようにする。

使い方:  python src/build_web.py   → web/index.html をダブルクリック
"""
import json
import shutil
from pathlib import Path

from aoi import AOIS

ROOT = Path(__file__).resolve().parent.parent
DATA, WEB = ROOT / "data", ROOT / "web"


def main():
    assets = WEB / "assets"
    if assets.exists():
        shutil.rmtree(assets)
    assets.mkdir(parents=True)
    places = []
    for key, aoi in AOIS.items():
        d = DATA / key
        if not (d / "changes.json").exists():
            continue
        dst = assets / key
        # 画面に出す（本物と判定された）変化の切り抜きだけをコピーする。誤検出の分は載せない
        changes = json.loads((d / "changes.json").read_text(encoding="utf-8"))
        (dst / "crops").mkdir(parents=True)
        for ch in changes:
            for side in ("before", "after"):
                shutil.copy(d / "crops" / f"{ch['id']}_{side}.png", dst / "crops")
        for f in ("before.png", "after.png", "overlay.png"):
            shutil.copy(d / f, dst / f)
        meta = json.loads((d / "after.json").read_text(encoding="utf-8"))
        ex_path = d / "explanations.json"
        sum_path = d / "vlm_summary.json"  # verify_vlm.py が書く「候補・本物・誤検出」の件数（0件表示に使う）
        places.append({
            "vlm_summary": json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else None,
            "key": key, "name": aoi["name"], "width": meta["width"], "height": meta["height"],
            "before_date": json.loads((d / "before.json").read_text(encoding="utf-8"))["date"],
            "after_date": meta["date"],
            "changes": changes,
            "explanations": json.loads(ex_path.read_text(encoding="utf-8")) if ex_path.exists() else {},
        })
    stats_path = WEB / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    (WEB / "data.js").write_text(
        "window.DATA = " + json.dumps({"places": places, "stats": stats}, ensure_ascii=False) + ";",
        encoding="utf-8")
    print(f"{len(places)} か所を web/ にまとめました")


if __name__ == "__main__":
    main()
