#!/usr/bin/env python3
"""
build_tiles.py  –  DWD ICON-EU (Open Data) -> siatki liczbowe WXG2 (raw DEFLATE) i pakiety offline

Warstwy:
  ceiling  – podstawa chmur (ceiling) w ft AGL            (DWD: CEILING − HSURF)
  cubase   – podstawa chmur konwekcyjnych (Cu) w ft AGL   (DWD: HBAS_CON − HSURF)
  vis      – widzialność / mgła w km (SZACUNEK)           (pochodna: QC na najniższym poziomie + RH 2 m)

Wyjście (katalog --out):
  index.json                                   lista klatek + legendy (czyta je aplikacja)
  g/<publikacja>/<warstwa>/<czas>/<region>.wxg    siatki liczbowe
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
import struct
import zlib
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

# ─────────────────────────────── konfiguracja ───────────────────────────────
BASE = os.environ.get("DWD_BASE", "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu").rstrip("/")
UA = "cloud-tiles-builder/1.0 (+github actions)"

BBOX = (41.0, 62.0, 2.0, 36.0)        # lat_min, lat_max, lon_min, lon_max – obszar siatki i kafelków
DLAT, DLON = 0.04, 0.06               # rozdzielczość siatki pośredniej (≈ 4–5 km)
REGIONS = {
    "poland": (47.8, 55.9, 12.5, 25.8),
    "centralEurope": (43.0, 59.0, 4.0, 34.0),
    "full": BBOX,
}
FORMAT_VERSION = 2
# Consecutive native model layers, bottom-up, with exact HHL interfaces.
PROFILE_LEVELS = list(range(74, 51, -1))
PROFILE_HEIGHT_SCALE = 25.0
PROFILE_HEIGHT_OFFSET = -2000.0
NODATA, NO_CLOUD = 65535, 65534
# Values encoded as uint16: 25 ft or 10 m of visibility; raw DEFLATE.
SCALES = {"ceiling": 25.0, "cubase": 25.0, "vis": 0.01}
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

def decode_grib(data, param=None):
    import eccodes
    gid = eccodes.codes_new_from_message(data)
    try:
        eccodes.codes_set(gid, "missingValue", 1e30)
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
        if param == 'CLC':
            units = str(eccodes.codes_get(gid, 'units')).strip().lower()
            if units in ('1','fraction','proportion','numeric','(0 - 1)','(0-1)'):
                vals = vals*100.0
            # DWD CLC is in percent unless ecCodes explicitly reports a fraction.
    finally:
        eccodes.codes_release(gid)
    vals[vals >= 1e29] = np.nan
    return vals


def fetch_field(param, run, step_h, level=None):
    data = http_get(param_url(param, run, step_h, level))
    if data is None:
        return None
    try:
        return decode_grib(data, param)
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
        self.far = d[:, 0] > 0.003         # ~19 km; nie ekstrapoluj daleko poza siatkę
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
    invalid = ~np.isfinite(ceil_m) | ~np.isfinite(hsurf_m)
    agl = np.maximum((ceil_m - hsurf_m) * FT, 0.0)
    return np.where(invalid, np.nan, np.where((ceil_m < 0) | (ceil_m > 20000), NONE_FT, agl))


def field_cubase(hbas_m, hsurf_m):
    invalid = ~np.isfinite(hbas_m) | ~np.isfinite(hsurf_m)
    no_cloud = (hbas_m <= -500) | (hbas_m > 20000) | (hbas_m < hsurf_m - 1)
    agl = np.maximum((hbas_m - hsurf_m) * FT, 0.0)
    return np.where(invalid, np.nan, np.where(no_cloud, NONE_FT, agl))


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
    valid = np.isfinite(qc) & np.isfinite(t2m) & np.isfinite(ps) & np.isfinite(rh2m) & (ps > 0) & (t2m > 150)
    return np.where(valid, np.clip(np.minimum(vis_fog, vis_haze), 0.05, 30.0), np.nan)


# ─────────────────────────────── kafelki ───────────────────────────────

def region_indices(regrid, region):
    south, north, west, east = REGIONS[region]
    # Include the nearest outer cell centers for the rectangular region.
    i0 = max(0, int(np.floor((south - BBOX[0]) / DLAT + 1e-8)))
    i1 = min(len(regrid.glat)-1, int(np.ceil((north-BBOX[0])/DLAT-1e-8)))
    j0 = max(0, int(np.floor((west-BBOX[2])/DLON+1e-8)))
    j1 = min(len(regrid.glon)-1, int(np.ceil((east-BBOX[2])/DLON-1e-8)))
    return i0, i1, j0, j1


def encode_grid(grid, regrid, region, layer):
    i0, i1, j0, j1 = region_indices(regrid, region)
    v = grid[i0:i1+1, j0:j1+1]
    good = np.isfinite(v)
    q = np.full(v.shape, NODATA, dtype='<u2')
    no_cloud = good & (v >= NONE_FT) if layer != 'vis' else np.zeros(v.shape, bool)
    numeric = good & ~no_cloud
    # Floor to preserve class thresholds (all thresholds divisible by scale).
    q[numeric] = np.clip(np.floor(v[numeric]/SCALES[layer]+1e-9), 0, NO_CLOUD-1).astype('<u2')
    q[no_cloud] = NO_CLOUD
    h, w = q.shape
    header = struct.pack('<4sIIiiii', b'WXG2', w, h, round(regrid.glat[i0]*1e6), round(regrid.glon[j0]*1e6), round(DLAT*1e6), round(DLON*1e6))
    # Byte shuffle improves compression without changing values.
    raw = q.view(np.uint8).reshape(-1,2).T.copy().tobytes()
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    return header + c.compress(raw) + c.flush()


def encode_volume(grids, regrid, region, height=False):
    i0, i1, j0, j1 = region_indices(regrid, region)
    a = grids[:, i0:i1+1, j0:j1+1]
    valid = np.isfinite(a)
    n, h, w = a.shape
    if height:
        q = np.full(a.shape, 65535, dtype='<u2')
        q[valid] = np.clip(np.round((a[valid] - PROFILE_HEIGHT_OFFSET)/PROFILE_HEIGHT_SCALE),0,65534).astype('<u2')
        raw = q.view(np.uint8).reshape(-1,2).T.copy().tobytes()
    else:
        q = np.full(a.shape, 255, dtype=np.uint8)
        # CLC fraction already converted to percent by GRIB decoder. 10% steps.
        q[valid] = np.clip(np.round(a[valid]/10),0,10).astype(np.uint8)
        raw = q.tobytes(order='C')
    head = struct.pack('<4sIIiiiiI', b'WXH2' if height else b'WXV2', w,h,round(regrid.glat[i0]*1e6),round(regrid.glon[j0]*1e6),round(DLAT*1e6),round(DLON*1e6),n)
    c = zlib.compressobj(5,zlib.DEFLATED,-15)
    return head+c.compress(raw)+c.flush()


def load_profile_heights(anchor, runs, regrid):
    """HHL is time invariant. Fetch once, not for each hourly forecast."""
    hs = []
    levels = [PROFILE_LEVELS[0]+1]+PROFILE_LEVELS
    def one(level):
        for r in [anchor]+[x for x in runs if x<anchor][:2]:
            v=fetch_field('HHL',r,0,level)
            if v is not None and len(v) > int(regrid.sel.max()): return regrid.apply(v,nearest=True)*FT
        return None
    with ThreadPoolExecutor(max_workers=5) as ex:
        hs=list(ex.map(one,levels))
    if any(v is None for v in hs):
        log('UWAGA: HHL niekompletne – publikuję warstwy powierzchniowe bez profilu CLC.')
        return None
    heights = np.stack(hs).astype(np.float32)
    # All valid cells must have strictly ordered half levels. Reject an incorrect HHL layout.
    finite = np.isfinite(heights).all(axis=0)
    if not finite.any() or np.any(np.diff(heights[:,finite],axis=0) <= 0):
        log('UWAGA: HHL ma nieprawidłową kolejność poziomów – profil pominięty.')
        return None
    return heights


def load_profile_clouds(run, step, regrid):
    """Direct native CLC, not an RH-derived cloud estimate."""
    def one(level):
        v = fetch_field('CLC',run,step,level)
        if v is None or len(v) <= int(regrid.sel.max()): return np.full(regrid.shape,np.nan,dtype=np.float32)
        grid = regrid.apply(v,nearest=True).astype(np.float32)
        return np.where((grid>=0)&(grid<=100.01),grid,np.nan)
    with ThreadPoolExecutor(max_workers=5) as ex:
        values=list(ex.map(one,PROFILE_LEVELS))
    return np.stack(values)


def write_profile_volume(out_dir, rel, grids, regrid, entries, height=False):
    os.makedirs(os.path.join(out_dir,rel),exist_ok=True)
    for region in REGIONS:
        path=f'{rel}/{region}.wxg'
        with open(os.path.join(out_dir,path),'wb') as f: f.write(encode_volume(grids,regrid,region,height))
        entries[region].append('/'+path)


def write_packs(out_dir, index, entries, tag):
    # WXP2: magic, entry count, then (path byte length, data length, UTF-8 path, WXG2 bytes).
    index['packs'] = {}
    for region, paths in entries.items():
        rel = f'p/{tag}/{region}.wxp'
        dest = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, 'wb') as f:
            f.write(struct.pack('<4sI', b'WXP2', len(paths)))
            for path in paths:
                with open(os.path.join(out_dir, path.lstrip('/')), 'rb') as source:
                    data = source.read()
                name = path.encode('utf-8')
                f.write(struct.pack('<II', len(name), len(data)))
                f.write(name); f.write(data)
        index['packs'][region] = {'path': '/' + rel, 'bytes': os.path.getsize(dest), 'count': len(paths)}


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
        cands = [r for r in runs if r <= anchor and r <= t and (t - r).total_seconds() / 3600.0 <= max_step_h]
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


def build(out_dir, frames_raw_iter, regrid, hsurf, run_anchor, args, published, profile_heights=None):
    generated = int(time.time())
    tag = run_anchor.strftime('%Y%m%dT%H') + '-' + str(generated)
    index = {"version": FORMAT_VERSION, "generated": generated,
             "run": run_anchor.strftime("%Y-%m-%dT%H:%M:%SZ"),
             "bbox": list(BBOX), "format": "wxg2-deflate-shuffle-u16",
             "regions": {k: list(v) for k,v in REGIONS.items()},
             "attribution": "Quelle: Deutscher Wetterdienst (DWD), ICON-EU. Daten verändert (Raster, pochodna widzialność).",
             "layers": {}}
    entries = {k: [] for k in REGIONS}
    for k in LAYER_ORDER:
        cfg = LAYERS[k]
        legend = [{"label": lab, "color": col or "transparent"} for lab,col in zip(cfg['labels'], cfg['colors'])]
        if k == 'cubase': legend.append({"label": "Brak Cu", "color": "transparent"})
        index['layers'][k] = {"title": cfg['title'], "unit": cfg['unit'], "legend": legend,
                              "edges": cfg['edges'], "scale": SCALES[k], "frames": []}
    if profile_heights is not None:
        hp=f'g/{tag}/profile/heights'
        write_profile_volume(out_dir,hp,profile_heights,regrid,entries,height=True)
        index['profile']={'heightsPath':'/'+hp, 'levels':PROFILE_LEVELS, 'heightScale':PROFILE_HEIGHT_SCALE,
                          'heightOffset':PROFILE_HEIGHT_OFFSET, 'frames':[]}
    for valid, raw in frames_raw_iter:
        vtag = valid.strftime('%Y%m%dT%H')
        fields = layer_fields(raw, hsurf)
        for k, field in fields.items():
            # Nearest preserves masks and threshold boundaries, without fictitious interpolation across clear areas.
            grid = regrid.apply(field, nearest=True)
            rel = f'g/{tag}/{k}/{vtag}'
            os.makedirs(os.path.join(out_dir, rel), exist_ok=True)
            for region in REGIONS:
                path = f'{rel}/{region}.wxg'
                data = encode_grid(grid, regrid, region, k)
                with open(os.path.join(out_dir,path),'wb') as f: f.write(data)
                entries[region].append('/'+path)
            index['layers'][k]['frames'].append({'time': int(valid.timestamp()), 'path': '/'+rel})
        if profile_heights is not None and raw.get('_cloudProfile') is not None:
            clouds=raw['_cloudProfile']
            if np.isfinite(clouds).any():
                rel=f'g/{tag}/profile/{vtag}'
                write_profile_volume(out_dir,rel,clouds,regrid,entries)
                index['profile']['frames'].append({'time':int(valid.timestamp()),'path':'/'+rel})
        log(f'  klatka {vtag} gotowa ({", ".join(fields)})')
    write_packs(out_dir, index, entries, tag)
    for region, pack in index['packs'].items():
        log(f"  Pakiet {region}: {pack['bytes']/1e6:.2f} MB / {pack['count']} plików")
    if 'profile' in index:
        log(f"  Profile CLC: {len(index['profile']['frames'])}/{len(index['layers']['ceiling']['frames'])} godzin")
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
        return j.get("version") == FORMAT_VERSION and j.get("run") == run_anchor.strftime("%Y-%m-%dT%H:%M:%SZ") and \
            all(j.get("layers", {}).get(k, {}).get("frames") for k in LAYER_ORDER) and all(j.get("packs", {}).get(k) for k in REGIONS)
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
    ap.add_argument("--surface-only", action="store_true", help="debug/awaryjnie: bez natywnych pól CLC/HHL")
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
    profile_heights = None if args.surface_only else load_profile_heights(anchor,runs,regrid)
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
            if profile_heights is not None:
                raw['_cloudProfile'] = load_profile_clouds(run,step,regrid)
            yield valid, raw

    index = build(args.out, gen(), regrid, hsurf, anchor, args, args.published, profile_heights)
    if not all(l["frames"] for l in index["layers"].values()):
        log("Brak pełnego zestawu warstw – zachowuję poprzednią publikację.")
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

    ground = regrid.apply(hs, nearest=True)*FT
    heights = np.stack([ground + k*200.0 for k in range(len(PROFILE_LEVELS)+1)]).astype(np.float32)
    def gen():
        for h in range(-1, 3):
            valid = anchor + dt.timedelta(hours=h)
            ph = 0.4 * h
            cloudy = np.sin((lat + ph) * 0.6) * np.cos((lon - ph) * 0.5)
            ceil_m = np.where(cloudy > 0.0, hs + 100 + 2500 * (1 - cloudy), 30000.)
            hb = np.where(cloudy < -0.3, hs + 1500 + 1500 * (-cloudy), -500.)
            qc = np.where(cloudy > 0.85, 3e-4, 0.0)
            yield valid, {
                "CEILING": ceil_m, "HBAS_CON": hb, "QC": qc,
                "T_2M": np.full(n, 278.0), "PS": np.full(n, 98000.0),
                "RELHUM_2M": 70 + 30 * np.clip(cloudy, 0, 1),
                "_cloudProfile": np.stack([regrid.apply(np.where((cloudy>0.3)&(k>=2)&(k<=7),80.,0.),nearest=True) for k in range(len(PROFILE_LEVELS))]).astype(np.float32),
            }

    index = build(out, gen(), regrid, hs, anchor, args, "", None if args.surface_only else heights)
    write_site(out, index)
    log("selftest OK ->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
