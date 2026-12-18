"""2020年と2026年の画像を比べて、変わった場所を見つける（CV部分）。

使い方:  python src/detect_change.py kikuyo
出力:    data/<aoi>/changes.json（変化ごとの種類・面積・位置・指標）
         data/<aoi>/crops/<id>_before.png, <id>_after.png
         data/<aoi>/overlay.png（変化を色分けした重ね図）
         data/<aoi>/idmap.npy（画素ごとに、どの変化か。verify_vlm.py が重ね図を描き直すのに使う）

いまは分光指数（NDVI など）のルールで分類しています。
自分のCVモデルに替えるときは classify() を差し替えてください（同じ形の配列を返せばOK）。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent / "data"
R = 6378137.0

# 変化の種類: (日本語名, 重ね図の色)
CLASSES = {
    1: ("緑地が造成地・建物になった", (255, 80, 60)),
    2: ("新しい建物・舗装ができた", (255, 170, 0)),
    3: ("海や水面が陸になった（埋め立て）", (0, 200, 255)),
    4: ("陸が水面になった", (40, 80, 255)),
    5: ("建物・舗装がなくなった（解体・更地）", (170, 80, 255)),
    6: ("暗い面が増えた（太陽光パネルの可能性）", (40, 40, 40)),
    7: ("緑が増えた", (60, 200, 80)),
}


def indices(b):
    eps = 1e-6
    ndvi = (b["nir"] - b["red"]) / (b["nir"] + b["red"] + eps)
    ndbi = (b["swir"] - b["nir"]) / (b["swir"] + b["nir"] + eps)
    mndwi = (b["green"] - b["swir"]) / (b["green"] + b["swir"] + eps)
    bright = (b["red"] + b["green"] + b["blue"]) / 3
    return {"ndvi": ndvi, "ndbi": ndbi, "mndwi": mndwi, "bright": bright}


def classify(before, after):
    """画素ごとの変化の種類（0=変化なし）を返す。自分のCVモデルに替えるならここ。"""
    a, b = indices(before), indices(after)
    d = {k: b[k] - a[k] for k in a}
    cls = np.zeros(a["ndvi"].shape, np.uint8)
    # 濁った水も水として扱う（0.2 だと濁った運河・湾が「陸」になっていた）
    water_a, water_b = a["mndwi"] > 0.0, b["mndwi"] > 0.0
    land_a, land_b = a["mndwi"] < -0.2, b["mndwi"] < -0.2
    wet = water_a | water_b  # どちらかの年で水なら、陸の変化には数えない
    cls[(a["ndvi"] < 0.15) & (b["ndvi"] > 0.45) & (d["ndvi"] > 0.3) & ~wet] = 7
    # 解体・更地: 前も後も緑のない所だけ（畑の作付けの違いを拾わない）
    bare = (a["ndvi"] < 0.2) & (b["ndvi"] < 0.25) & (np.abs(d["ndvi"]) < 0.15)
    cls[(a["ndbi"] > -0.05) & (d["ndbi"] < -0.15) & bare & ~wet] = 5
    # 新しい建物: 後の年が暗すぎる所（ビルの影）は除く
    cls[(d["ndbi"] > 0.12) & (d["ndvi"] > -0.2) & (b["bright"] > 0.05) & ~wet] = 2
    cls[(a["ndvi"] > 0.45) & (d["ndvi"] < -0.3) & ~wet] = 1
    # 暗くて緑のない面（太陽光パネルに多い）。ビルの影と区別するため、もとは緑だった所だけ
    cls[(a["ndvi"] > 0.3) & (b["ndvi"] < 0.2) & (b["bright"] < 0.06) & (d["bright"] < 0.0) & ~wet] = 6
    # 水と陸の入れ替わりは、はっきり陸→はっきり水 の所だけ
    cls[land_a & (b["mndwi"] > 0.2)] = 4
    cls[(a["mndwi"] > 0.2) & land_b] = 3
    return cls


# 種類ごとの最小面積（m²）。畑や影の細かい誤検出が出やすい種類は大きめに
# 注: この足切りは Web メルカトル上の m²（画素数×100）で比べている。地上ではこの約0.7倍（日本付近）。
#     候補の顔ぶれを変えないよう、足切りはこのままにしている
MIN_AREA = {1: 10000, 2: 3000, 3: 3000, 4: 3000, 5: 10000, 6: 10000, 7: 10000}


def clean(cls, px_area):
    out = np.zeros_like(cls)
    for c in CLASSES:
        min_px = int(MIN_AREA.get(c, 3000) / px_area)
        m = ndimage.binary_opening(cls == c, iterations=1)
        m = ndimage.binary_closing(m, iterations=1)
        lab, n = ndimage.label(m)
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        # 幅が5画素（50m）に満たない細い線（ビルの縁の影など）は捨てる
        core = ndimage.binary_erosion(m, iterations=2)
        has_core = ndimage.maximum(core, lab, range(1, n + 1)) if n else []
        for i, s in enumerate(sizes, 1):
            if s >= min_px and has_core[i - 1]:
                out[lab == i] = c
    return out


def pixel_to_lonlat(meta, px, py):
    lon1, lat1, lon2, lat2 = meta["bbox"]
    x0 = R * math.radians(lon1)
    y0 = R * math.log(math.tan(math.pi / 4 + math.radians(lat2) / 2))
    x, y = x0 + px * meta["pixel_m"], y0 - py * meta["pixel_m"]
    return math.degrees(x / R), math.degrees(math.atan(math.sinh(y / R)))


def crop(img, box, pad=8):
    y1, x1, y2, x2 = box
    h, w = img.shape[:2]
    return img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]


def run(key):
    d = ROOT / key
    before = dict(np.load(d / "before.npz"))
    after = dict(np.load(d / "after.npz"))
    meta_b = json.loads((d / "before.json").read_text(encoding="utf-8"))
    meta_a = json.loads((d / "after.json").read_text(encoding="utf-8"))
    px_area = meta_a["pixel_m"] ** 2
    cls = clean(classify(before, after), px_area)
    ib, ia = indices(before), indices(after)
    rgb_b = np.array(Image.open(d / "before.png"))
    rgb_a = np.array(Image.open(d / "after.png"))
    (d / "crops").mkdir(exist_ok=True)

    changes, masks = [], []
    for c, (name, _) in CLASSES.items():
        lab, n = ndimage.label(cls == c)
        for i, sl in enumerate(ndimage.find_objects(lab), 1):
            m = lab[sl] == i
            masks.append((sl, m))
            box = (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop)
            cy, cx = ndimage.center_of_mass(lab == i)
            lon, lat = pixel_to_lonlat(meta_a, cx, cy)
            # 画素は Web メルカトルで10m四方。メルカトルは緯度 φ で長さが 1/cos φ 倍に伸びるので、
            # 地上の面積は 画素数×100 に cos²φ を掛けたもの（候補の重心の緯度で補正）
            area_merc = float(m.sum() * px_area)
            area = area_merc * math.cos(math.radians(lat)) ** 2
            stat = {k: [round(float(ib[k][sl][m].mean()), 3), round(float(ia[k][sl][m].mean()), 3)]
                    for k in ("ndvi", "ndbi", "mndwi", "bright")}
            cid = f"{key}-{len(changes) + 1:03d}"
            Image.fromarray(crop(rgb_b, box)).save(d / "crops" / f"{cid}_before.png")
            Image.fromarray(crop(rgb_a, box)).save(d / "crops" / f"{cid}_after.png")
            changes.append({
                "id": cid, "type": name, "class": c, "area_m2": round(area),
                # 補正前の値。判定の記録・解説の照合（key）に使う。表示には使わない
                "area_m2_mercator": round(area_merc),
                "lat": round(lat, 5), "lon": round(lon, 5),
                "box_px": [int(v) for v in box],
                "before_date": meta_b["date"], "after_date": meta_a["date"],
                "indices_before_after": stat,
            })
    # 並び（= idmap の番号）は画素数の多い順。補正の cos² は場所でわずかに違うので、補正前の値で並べる
    order = sorted(range(len(changes)), key=lambda k: -changes[k]["area_m2_mercator"])
    idmap = np.zeros(cls.shape, np.int32)  # 0=変化なし、k=changes の k 番目（1始まり）
    for rank, k in enumerate(order, 1):
        sl, m = masks[k]
        idmap[sl][m] = rank
    changes = [changes[k] for k in order]
    np.save(d / "idmap.npy", idmap)

    overlay = (rgb_a * 0.55).astype(np.uint8)
    for c, (_, color) in CLASSES.items():
        overlay[cls == c] = color
    Image.fromarray(overlay).save(d / "overlay.png")
    (d / "changes.json").write_text(json.dumps(changes, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{key}: 変化 {len(changes)} か所")
    return changes


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "kikuyo")
