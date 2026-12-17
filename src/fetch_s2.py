"""Sentinel-2（無料の衛星画像, 10m解像度）を2020年と2026年について取ってくる。

使い方:  python src/fetch_s2.py kikuyo
出力:    data/<aoi>/before.npz, after.npz（反射率）と before.png, after.png（見た目用）

雲の少ない日を自動で選びます。データは Element84 の Earth Search (AWS公開データ) を使います。
"""
import json
import sys
from pathlib import Path

import numpy as np
import requests
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from PIL import Image

from aoi import AOIS, YEARS

STAC = "https://earth-search.aws.element84.com/v1/search"
BANDS = {"blue": "blue", "green": "green", "red": "red", "nir": "nir", "swir": "swir16"}
PIXEL = 10.0  # m
DST_CRS = "EPSG:3857"
ROOT = Path(__file__).resolve().parent.parent / "data"


def search(bbox, start, end, max_cloud=20, limit=30):
    body = {
        "collections": ["sentinel-2-l2a"],
        "bbox": list(bbox),
        "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": max_cloud}},
        "limit": limit,
    }
    r = requests.post(STAC, json=body, timeout=60)
    r.raise_for_status()
    items = r.json()["features"]
    return sorted(items, key=lambda it: it["properties"].get("eo:cloud_cover", 100))


def target_grid(bbox):
    x1, y1, x2, y2 = transform_bounds("EPSG:4326", DST_CRS, *bbox)
    w, h = int((x2 - x1) / PIXEL), int((y2 - y1) / PIXEL)
    return from_origin(x1, y2, PIXEL, PIXEL), w, h


def read_asset(href, transform, w, h, resampling=Resampling.bilinear):
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES"):
        with rasterio.open(href) as src:
            with WarpedVRT(src, crs=DST_CRS, transform=transform, width=w, height=h,
                           resampling=resampling) as vrt:
                return vrt.read(1).astype(np.float32)


def cloud_fraction(item, transform, w, h):
    scl = read_asset(item["assets"]["scl"]["href"], transform, w, h, Resampling.nearest)
    bad = np.isin(scl, [0, 1, 3, 8, 9, 10])  # 欠損・影・雲・巻雲
    return float(bad.mean())


def to_reflectance(raw, item):
    p = item["properties"]
    baseline = float(p.get("s2:processing_baseline", "0") or 0)
    if baseline >= 4.0 and not p.get("earthsearch:boa_offset_applied", False):
        raw = raw - 1000.0
    return np.clip(raw / 10000.0, 0, 1)


def rgb_png(b, path, gain=3.2):
    rgb = np.stack([b["red"], b["green"], b["blue"]], -1) * gain
    rgb = np.clip(rgb, 0, 1) ** (1 / 1.2)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(path)


def fetch(aoi_key, label, n_check=6):
    aoi = AOIS[aoi_key]
    start, end = YEARS[label]
    transform, w, h = target_grid(aoi["bbox"])
    items = search(aoi["bbox"], start, end)
    if not items:
        raise SystemExit(f"{label}: 雲の少ない画像が見つかりませんでした")
    # 上位いくつかについて、この範囲だけの雲の割合を見て一番きれいな日を選ぶ
    scored = []
    for it in items[:n_check]:
        cf = cloud_fraction(it, transform, w, h)
        print(f"  {label} {it['properties']['datetime'][:10]} 雲 {cf:.1%}")
        scored.append((cf, it))
    cf, best = min(scored, key=lambda t: t[0])
    bands = {k: to_reflectance(read_asset(best["assets"][a]["href"], transform, w, h), best)
             for k, a in BANDS.items()}
    out = ROOT / aoi_key
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{label}.npz", **bands)
    rgb_png(bands, out / f"{label}.png")
    meta = {"date": best["properties"]["datetime"][:10], "scene": best["id"], "cloud": round(cf, 3),
            "bbox": aoi["bbox"], "pixel_m": PIXEL, "width": w, "height": h}
    (out / f"{label}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{label}: {meta['date']} を保存（雲 {cf:.1%}）")
    return meta


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else "kikuyo"
    for label in ("before", "after"):
        fetch(key, label)
