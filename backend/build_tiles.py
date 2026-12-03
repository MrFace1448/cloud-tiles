#!/usr/bin/env python3
"""
build_tiles.py  –  DWD ICON-EU (Open Data) -> kafelki PNG 512 px (Web Mercator, XYZ)

Warstwy:
  ceiling  – podstawa chmur (ceiling) w ft AGL            (DWD: CEILING − HSURF)
  cubase   – podstawa chmur konwekcyjnych (Cu) w ft AGL   (DWD: HBAS_CON − HSURF)
  vis      – widzialność / mgła w km (SZACUNEK)           (pochodna: QC na najniższym poziomie + RH 2 m)

Wyjście (katalog --out):
  index.json                                   lista klatek + legendy (czyta je aplikacja)
  t/<run>/<warstwa>/<czas>/<z>/<x>/<y>.png     kafelki
  index.html                                   prosta strona informacyjna

Źródło: https://opendata.dwd.de/weather/nwp/v1/m/icon-eu  (siatka natywna, trójkątna).
Atrybucja: „Quelle: Deutscher Wetterdienst (DWD)" + informacja, że dane zostały zmodyfikowane.
"""
import argparse
import datetime as dt
import io
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

# ─────────────────────────────── konfiguracja ───────────────────────────────
BASE = os.environ.get("DWD_BASE", "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu").rstrip("/")
UA = "cloud-tiles-builder/1.0 (+github actions)"

BBOX = (41.0, 62.0, 2.0, 36.0)        # lat_min, lat_max, lon_min, lon_max – obszar siatki i kafelków
DLAT, DLON = 0.04, 0.06               # rozdzielczość siatki pośredniej (≈ 4–5 km)
TILE = 512
ZMIN, ZMAX = 2, 6                     # aplikacja wycina z z=6 wyższe poziomy (RadarWx.maxNativeZ = 6)
FT = 3.28084
NONE_FT = 99999.0

LAYERS = {
    "ceiling": {
        # Uproszczona skala ceiling (ft AGL).
        "title": "Podstawa chmur (ceiling)",
        "unit": "ft AGL",
        "edges": [500, 1000, 1500, 3000],
        "labels": ["<500", "500–1000", "1000–1500", "1500–3000", "≥3000"],
        "colors": ["#9333EA", "#DC2626", "#F97316", "#FACC15", None],
        "lo": 50.0, "hi": 30000.0,
    },
    "cubase": {
        "title": "Podstawa Cu (konwekcja)",
        "unit": "ft AGL",
        "edges": [500, 1000, 1500, 3000, 5000],
        "labels": ["<500", "500–1000", "1000–1500", "1500–3000", "3000–5000", "≥5000"],
        "colors": ["#9333EA", "#DC2626", "#F97316", "#FACC15", "#22C55E", "#60A5FA"],
        "lo": 50.0, "hi": 30000.0,
        "nearest": True,  # preserve convection mask, do not blend with missing values
    },
    "vis": {
        "title": "Widzialność / mgła (szacunek)",
        "unit": "km",
        # Skala widzialności do planowania VFR (km).
        "edges": [2, 5, 8, 10, 15],
        "labels": ["<2", "2–5", "5–8", "8–10", "10–15", "≥15"],
        "colors": ["#9333EA", "#DC2626", "#F97316", "#FACC15", "#60A5FA", None],
        "lo": 0.05, "hi": 30.0,
    },
}
LAYER_ORDER = ["ceiling", "cubase", "vis"]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ─────────────────────────────── HTTP ───────────────────────────────

def http_get(url, retries=3, timeout=90, rng=None):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            if rng:
                req.add_header("Range", rng)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 + attempt * 3)
                continue
            return None
        except Exception:
            if attempt < retries - 1:
                time.sleep(2 + attempt * 3)
                continue
            return None
    return None


def exists(url):
    return http_get(url, retries=2, timeout=30, rng="bytes=0-0") is not None


# ─────────────────────────────── adresy DWD ───────────────────────────────

def run_str(run):                      # 2026-12-02T09:00
    return run.strftime("%Y-%m-%dT%H:%M")


def step_str(h):                       # PT003H00M
    return "PT%03dH00M" % h


def param_url(param, run, step_h, level=None):
    s = step_str(step_h)
    if level is None:
        return f"{BASE}/p/{param}/r/{run_str(run)}/s/{s}.grib2"
    return f"{BASE}/p/{param}/lvt1/150/lv1/{level}/r/{run_str(run)}/s/{s}.grib2"


def list_runs():
    html = http_get(f"{BASE}/p/CEILING/r/")
    if not html:
        raise RuntimeError("Nie mogę pobrać listy przebiegów z DWD (sprawdź DWD_BASE / ścieżkę v1).")
    txt = html.decode("utf-8", "ignore")
    runs = set()
    for m in re.finditer(r"(\d{4}-\d{2}-\d{2}T\d{2})(?:%3A|:)(\d{2})", txt):
        try:
            runs.add(dt.datetime.strptime(m.group(1) + m.group(2), "%Y-%m-%dT%H%M").replace(tzinfo=dt.timezone.utc))
        except ValueError:
            pass
    return sorted(runs, reverse=True)


# ─────────────────────────────── GRIB ───────────────────────────────

def decode_grib(data):
    import eccodes
    gid = eccodes.codes_new_from_message(data)
    try:
        eccodes.codes_set(gid, "missingValue", 1e30)
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
    finally:
        eccodes.codes_release(gid)
    vals[vals >= 1e29] = np.nan
    return vals


def fetch_field(param, run, step_h, level=None):
    data = http_get(param_url(param, run, step_h, level))
    if data is None:
        return None
    try:
        return decode_grib(data)
    except Exception as e:                                       # noqa: BLE001
        log(f"  ! dekodowanie {param} nie powiodło się: {e}")
        return None


# ─────────────────────────────── regridding ───────────────────────────────

def to_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


class Regridder:
    """Siatka trójkątna ICON -> regularna siatka lat/lon (IDW z 3 najbliższych komórek)."""

    def __init__(self, clat_deg, clon_deg):
        pad = 1.0
        m = (clat_deg >= BBOX[0] - pad) & (clat_deg <= BBOX[1] + pad) & \
            (clon_deg >= BBOX[2] - pad) & (clon_deg <= BBOX[3] + pad)
        self.sel = np.nonzero(m)[0]
        if self.sel.size < 1000:
            raise RuntimeError("Za mało komórek siatki w obszarze – zła siatka CLAT/CLON?")
        tree = cKDTree(to_xyz(clat_deg[self.sel], clon_deg[self.sel]))
        self.glat = np.arange(BBOX[0], BBOX[1] + 1e-9, DLAT)
        self.glon = np.arange(BBOX[2], BBOX[3] + 1e-9, DLON)
        LON, LAT = np.meshgrid(self.glon, self.glat)
        d, idx = tree.query(to_xyz(LAT.ravel(), LON.ravel()), k=3)
        w = 1.0 / np.maximum(d, 1e-9) ** 2
        self.idx = idx
        self.w = w / w.sum(axis=1, keepdims=True)
        # punkty poza zasięgiem modelu (daleko od najbliższej komórki) -> NaN
        self.far = d[:, 0] > 0.02          # ≈ 127 km na jednostkowej sferze
        self.shape = LAT.shape

    def apply(self, field, nearest=False):
        if nearest:
            out = field[self.sel][self.idx[:, 0]].copy()
            out[self.far] = np.nan
            return out.reshape(self.shape)
        v = field[self.sel][self.idx]
        ok = np.isfinite(v)
        w = self.w * ok
        s = w.sum(axis=1)
        out = np.where(s > 0, (np.nan_to_num(v) * w).sum(axis=1) / np.where(s > 0, s, 1), np.nan)
        out[self.far] = np.nan
        return out.reshape(self.shape)


# ─────────────────────────────── pola pochodne ───────────────────────────────

def tf(values, lo, hi):
    return np.log10(np.clip(values, lo, hi))


def field_ceiling(ceil_m, hsurf_m):
    invalid = ~np.isfinite(ceil_m) | (ceil_m < 0) | (ceil_m > 20000)
    agl = np.maximum((ceil_m - hsurf_m) * FT, 0.0)
    return np.where(invalid, NONE_FT, agl)


def field_cubase(hbas_m, hsurf_m):
    invalid = ~np.isfinite(hbas_m) | ~np.isfinite(hsurf_m) | (hbas_m == -500) | (hbas_m < -500) | (hbas_m > 20000) | (hbas_m < hsurf_m - 1)
    agl = np.maximum((hbas_m - hsurf_m) * FT, 0.0)
    return np.where(invalid, np.nan, agl)


def field_vis_km(qc, t2m, ps, rh2m):
    """Szacunek widzialności:
       mgła  – ekstynkcja z wody chmurowej na najniższym poziomie modelu (Kunkel 1984), Koschmieder 3.912/ext
       zamglenie – RH 2 m (formuła RUC/FSL: 60·exp(−2.5·(RH−15)/80) km), tylko gdy RH ≥ 90 %."""
    rho = ps / (287.05 * np.maximum(t2m, 150.0))
    qc_gm3 = np.maximum(np.nan_to_num(qc), 0.0) * rho * 1000.0
    ext = 144.7 * np.power(np.maximum(qc_gm3, 1e-9), 0.88)
    vis_fog = np.where(qc_gm3 > 1e-3, 3.912 / np.maximum(ext, 1e-6), 99.0)
    rh = np.clip(np.nan_to_num(rh2m, nan=0.0), 15.0, 100.0)
    vis_haze = np.where(np.nan_to_num(rh2m, nan=0.0) >= 90.0, 60.0 * np.exp(-2.5 * (rh - 15.0) / 80.0), 99.0)
    return np.clip(np.minimum(vis_fog, vis_haze), 0.05, 30.0)


# ─────────────────────────────── kafelki ───────────────────────────────

def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def build_palette(cfg):
    pal, alpha = [], []
    for c in cfg["colors"]:
        if c is None:
            pal += [0, 0, 0]
            alpha.append(0)
        else:
            pal += list(hex_rgb(c))
            alpha.append(232)
    return pal, bytes(alpha)


def tile_range(z):
    n = 2 ** z

    def merc_y(lat):
        s = math.sin(math.radians(lat))
        return 0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)

    x0 = int(math.floor((BBOX[2] + 180) / 360 * n))
    x1 = int(math.floor((BBOX[3] + 180) / 360 * n))
    y0 = int(math.floor(merc_y(BBOX[1]) * n))
    y1 = int(math.floor(merc_y(BBOX[0]) * n))
    return range(max(0, x0), min(n - 1, x1) + 1), range(max(0, y0), min(n - 1, y1) + 1)


def png_bytes(img, **kw):
    b = io.BytesIO()
    img.save(b, format="PNG", optimize=True, **kw)
    return b.getvalue()


def make_tile(grid_t, edges_t, nodata, z, x, y, glat0, glon0, nearest=False):
    """Zwraca indeksy klas (uint8) 512×512. NaN / poza siatką -> klasa `nodata`."""
    n = 2 ** z
    i = np.arange(TILE) + 0.5
    px = (x * TILE + i) / (TILE * n)
    py = (y * TILE + i) / (TILE * n)
    lon = px * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * py))))
    gj = (lon - glon0) / DLON
    gi = (lat - glat0) / DLAT
    GI, GJ = np.meshgrid(gi, gj, indexing="ij")
    inside = (GI >= 0) & (GI <= grid_t.shape[0] - 1) & (GJ >= 0) & (GJ <= grid_t.shape[1] - 1)
    vals = map_coordinates(grid_t, [GI, GJ], order=0 if nearest else 1, mode="nearest")
    cls = np.searchsorted(edges_t, np.nan_to_num(vals, nan=0.0), side="right").astype(np.uint8)
    cls[~inside | ~np.isfinite(vals)] = nodata
    return cls


def write_layer_frame(out_dir, rel_path, grid_t, cfg, transparent_png, pool):
    edges_t = np.log10(np.array(cfg["edges"], dtype=np.float64))
    pal, alpha = build_palette(cfg)                 # len(edges)+1 klas
    nodata = len(cfg["edges"]) + 1                  # dodatkowa, zawsze przezroczysta
    pal = pal + [0, 0, 0]
    alpha = alpha + bytes([0])
    alpha_arr = np.frombuffer(alpha, dtype=np.uint8)
    full_pal = pal + [0] * (768 - len(pal))
    glat0, glon0 = BBOX[0], BBOX[2]

    jobs = []
    for z in range(ZMIN, ZMAX + 1):
        xs, ys = tile_range(z)
        for x in xs:
            for y in ys:
                jobs.append((z, x, y))

    def work(job):
        z, x, y = job
        cls = make_tile(grid_t, edges_t, nodata, z, x, y, glat0, glon0, nearest=cfg.get("nearest", False))
        path = os.path.join(out_dir, rel_path, str(z), str(x))
        os.makedirs(path, exist_ok=True)
        fn = os.path.join(path, f"{y}.png")
        if not np.any(alpha_arr[cls] > 0):
            with open(fn, "wb") as f:
                f.write(transparent_png)
            return
        im = Image.fromarray(cls, mode="P")
        im.putpalette(full_pal)
        with open(fn, "wb") as f:
            f.write(png_bytes(im, transparency=alpha))

    list(pool.map(work, jobs))


def transparent_tile():
    im = Image.new("P", (TILE, TILE), 0)
    im.putpalette([0, 0, 0] * 256)
    return png_bytes(im, transparency=bytes([0]))


# ─────────────────────────────── pobieranie klatek ───────────────────────────────

NEED = [("CEILING", None), ("HBAS_CON", None), ("QC", 74), ("T_2M", None), ("PS", None), ("RELHUM_2M", None)]


def fetch_frame(run, step_h):
    """Zwraca słownik surowych pól dla (przebieg, krok) albo None, gdy brak CEILING."""
    res = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {name: ex.submit(fetch_field, name, run, step_h, lvl) for name, lvl in NEED}
        for name, fu in futs.items():
            res[name] = fu.result()
    if res["CEILING"] is None:
        return None
    return res


def plan_frames(anchor, runs, past_h, max_step_h):
    frames = []
    for off in range(-past_h, max_step_h + 1):
        t = anchor + dt.timedelta(hours=off)
        cands = [r for r in runs if r <= t and (t - r).total_seconds() / 3600.0 <= max_step_h]
        if not cands:
            continue
        r = max(cands)
        frames.append((t, r, int((t - r).total_seconds() // 3600)))
    return frames


def pick_anchor(runs, max_step_h):
    for r in runs[:6]:
        if exists(param_url("CEILING", r, max_step_h)) and exists(param_url("RELHUM_2M", r, max_step_h)):
            return r
    return None


def load_static(anchor, runs):
    for r in [anchor] + [x for x in runs if x < anchor][:2]:
        clat = fetch_field("CLAT", r, 0)
        clon = fetch_field("CLON", r, 0)
        hs = fetch_field("HSURF", r, 0)
        if clat is not None and clon is not None and hs is not None:
            if np.nanmax(np.abs(clat)) <= 7.0:        # radiany -> stopnie
                clat, clon = np.degrees(clat), np.degrees(clon)
            if not (len(clat) == len(clon) == len(hs)):
                raise RuntimeError("CLAT/CLON/HSURF mają różne długości")
            return clat, clon, hs
    raise RuntimeError("Nie udało się pobrać siatki (CLAT/CLON) i HSURF.")


# ─────────────────────────────── główny proces ───────────────────────────────

def layer_fields(raw, hsurf):
    out = {}
    out["ceiling"] = field_ceiling(raw["CEILING"], hsurf)
    if raw.get("HBAS_CON") is not None:
        out["cubase"] = field_cubase(raw["HBAS_CON"], hsurf)
    if all(raw.get(k) is not None for k in ("QC", "T_2M", "PS", "RELHUM_2M")):
        out["vis"] = field_vis_km(raw["QC"], raw["T_2M"], raw["PS"], raw["RELHUM_2M"])
    return out


def build(out_dir, frames_raw_iter, regrid, hsurf, run_anchor, args, published):
    tmp_png = transparent_tile()
    index = {
        "version": 1,
        "generated": int(time.time()),
        "run": run_anchor.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tileSize": TILE, "minZoom": ZMIN, "maxZoom": ZMAX, "bbox": list(BBOX),
        "attribution": "Quelle: Deutscher Wetterdienst (DWD), ICON-EU. Daten verändert (Raster, Farbskala, pochodna widzialność).",
        "layers": {},
    }
    for k in LAYER_ORDER:
        cfg = LAYERS[k]
        legend = []
        for lab, col in zip(cfg["labels"], cfg["colors"]):
            if col:
                legend.append({"label": lab, "color": col})
        index["layers"][k] = {"title": cfg["title"], "unit": cfg["unit"], "legend": legend, "frames": []}

    run_tag = run_anchor.strftime("%Y%m%dT%H")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for valid, raw in frames_raw_iter:
            vtag = valid.strftime("%Y%m%dT%H")
            fields = layer_fields(raw, hsurf)
            for k, field in fields.items():
                cfg = LAYERS[k]
                grid = regrid.apply(field, nearest=cfg.get("nearest", False))
                grid_t = tf(grid, cfg["lo"], cfg["hi"])
                rel = f"t/{run_tag}/{k}/{vtag}"
                write_layer_frame(out_dir, rel, grid_t, cfg, tmp_png, pool)
                index["layers"][k]["frames"].append({"time": int(valid.timestamp()), "path": "/" + rel})
            log(f"  klatka {vtag} gotowa ({', '.join(fields)})")
    return index


def write_site(out_dir, index):
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write("<!doctype html><meta charset=utf-8><title>Cloud tiles</title>"
                "<h3>Cloud tiles (ICON-EU)</h3><p>Przebieg: %s</p><p>%s</p><p><a href='index.json'>index.json</a></p>"
                % (index["run"], index["attribution"]))


def set_output(key, val):
    p = os.environ.get("GITHUB_OUTPUT")
    if p:
        with open(p, "a") as f:
            f.write(f"{key}={val}\n")
    log(f"[output] {key}={val}")


def already_published(url, run_anchor):
    if not url:
        return False
    data = http_get(url, retries=1, timeout=20)
    if not data:
        return False
    try:
        j = json.loads(data)
        return j.get("run") == run_anchor.strftime("%Y-%m-%dT%H:%M:%SZ") and \
            all(len(l.get("frames", [])) > 0 for l in j.get("layers", {}).values())
    except Exception:                                            # noqa: BLE001
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="site")
    ap.add_argument("--past-hours", type=int, default=3)
    ap.add_argument("--max-step", type=int, default=36)
    ap.add_argument("--published", default="", help="URL index.json już opublikowanego serwisu (pomija budowanie, gdy ten sam przebieg)")
    ap.add_argument("--selftest", action="store_true", help="dane syntetyczne, bez DWD i eccodes")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest(args)

    runs = list_runs()
    log("Przebiegi na serwerze:", ", ".join(r.strftime("%d %H") for r in runs[:8]))
    anchor = pick_anchor(runs, args.max_step)
    if anchor is None:
        log("Brak kompletnego przebiegu (jeszcze się wgrywa?). Kończę bez zmian.")
        set_output("changed", "false")
        return 0
    log("Przebieg bazowy:", anchor.isoformat())
    if not args.force and already_published(args.published, anchor):
        log("Ten przebieg jest już opublikowany – nic do zrobienia.")
        set_output("changed", "false")
        return 0

    clat, clon, hsurf = load_static(anchor, runs)
    regrid = Regridder(clat, clon)
    plan = plan_frames(anchor, runs, args.past_hours, args.max_step)
    log(f"Klatek do zrobienia: {len(plan)}")

    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out, exist_ok=True)

    def gen():
        for valid, run, step in plan:
            raw = fetch_frame(run, step)
            if raw is None:
                log(f"  pominięto {valid:%d %H}Z (brak CEILING z przebiegu {run:%d %H}Z +{step}h)")
                continue
            yield valid, raw

    index = build(args.out, gen(), regrid, hsurf, anchor, args, args.published)
    if not any(l["frames"] for l in index["layers"].values()):
        log("Nie powstała żadna klatka – przerywam.")
        set_output("changed", "false")
        return 1
    write_site(args.out, index)
    set_output("changed", "true")
    return 0


# ─────────────────────────────── test na danych syntetycznych ───────────────────────────────

def selftest(args):
    rng = np.random.default_rng(1)
    n = 120000
    lat = rng.uniform(38, 64, n)
    lon = rng.uniform(0, 40, n)
    hs = 150 + 400 * np.exp(-((lat - 49.5) ** 2 + (lon - 20) ** 2) / 4)       # „Tatry"
    regrid = Regridder(lat, lon)
    anchor = dt.datetime(2026, 12, 2, 9, tzinfo=dt.timezone.utc)
    out = args.out
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)

    def gen():
        for h in range(-1, 3):
            valid = anchor + dt.timedelta(hours=h)
            ph = 0.4 * h
            cloudy = np.sin((lat + ph) * 0.6) * np.cos((lon - ph) * 0.5)
            ceil_m = np.where(cloudy > 0.0, hs + 100 + 2500 * (1 - cloudy), np.nan)
            hb = np.where(cloudy < -0.3, hs + 1500 + 1500 * (-cloudy), np.nan)
            qc = np.where(cloudy > 0.85, 3e-4, 0.0)
            yield valid, {
                "CEILING": ceil_m, "HBAS_CON": hb, "QC": qc,
                "T_2M": np.full(n, 278.0), "PS": np.full(n, 98000.0),
                "RELHUM_2M": 70 + 30 * np.clip(cloudy, 0, 1),
            }

    index = build(out, gen(), regrid, hs, anchor, args, "")
    write_site(out, index)
    log("selftest OK ->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
