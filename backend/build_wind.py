#!/usr/bin/env python3
"""Publish NOAA GFS 0.25 degree U/V wind, independent of cloud tiles.
Contract: little-endian interleaved int16 (tenths of knot), south->north,
west->east, per pressure level. Forecast times are Unix UTC seconds.
"""
import argparse
import base64
import datetime as dt
import io
import json
import pathlib
import time
import tempfile
import numpy as np
import requests
import eccodes as ec

UTC = dt.timezone.utc
LEVELS = (1000, 950, 850, 700, 500, 400, 300, 250, 200, 150)  # up to ~FL446
LAT0, LAT1, LON0, LON1, STEP = 35, 65, -15, 40, .25
ROWS, COLS = round((LAT1-LAT0)/STEP)+1, round((LON1-LON0)/STEP)+1
HOURS = tuple(range(0, 25, 3)) + (30, 36, 42, 48)  # f000..f024 co 3 h, potem co 6 h do +48 h
FILTER = 'https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl'


def fetch(session, run, hour, left, right):
    p = {'file': f'gfs.t{run:%H}z.pgrb2.0p25.f{hour:03}',
         'dir': f'/gfs.{run:%Y%m%d}/{run:%H}/atmos', 'var_UGRD': 'on',
         'var_VGRD': 'on', 'subregion': '', 'leftlon': left, 'rightlon': right,
         'toplat': LAT1, 'bottomlat': LAT0}
    p.update({f'lev_{level}_mb': 'on' for level in LEVELS})
    response = session.get(FILTER, params=p, timeout=(15, 90))
    response.raise_for_status()
    if not response.content.startswith(b'GRIB'):
        raise ValueError(f'not a GRIB response ({run:%Y%m%d%H} f{hour:03})')
    return response.content


def decode(blob, fields, run, hour):
    # ecCodes requires a real seekable binary file (not BytesIO on all wheels).
    with tempfile.TemporaryFile() as f:
        f.write(blob); f.seek(0)
        while True:
            h = ec.codes_grib_new_from_file(f)
            if h is None: break
            try:
                short = ec.codes_get(h, 'shortName')
                level = int(ec.codes_get(h, 'level'))
                if short not in ('u', 'v') or level not in LEVELS: continue
                if ec.codes_get(h, 'typeOfLevel') != 'isobaricInhPa': continue
                if int(ec.codes_get(h, 'dataDate')) != int(run.strftime('%Y%m%d')) or int(ec.codes_get(h, 'dataTime')) != run.hour*100 or int(ec.codes_get(h,'endStep')) != hour:
                    raise ValueError('GRIB cycle/forecast mismatch')
                if ec.codes_get(h, 'units') not in ('m s**-1', 'm/s', 'm s-1'):
                    raise ValueError('unexpected wind unit')
                lat = ec.codes_get_array(h, 'latitudes')
                lon = (ec.codes_get_array(h, 'longitudes') + 180) % 360 - 180
                vals = ec.codes_get_values(h)
                y = np.rint((lat-LAT0)/STEP).astype(int)
                x = np.rint((lon-LON0)/STEP).astype(int)
                inside = ((y>=0)&(y<ROWS)&(x>=0)&(x<COLS)&
                          (np.abs(lat-(LAT0+y*STEP))<1e-5)&(np.abs(lon-(LON0+x*STEP))<1e-5))
                if np.any(~np.isfinite(vals[inside])) or np.any(np.abs(vals[inside])>205):
                    raise ValueError('invalid/missing wind value')
                fields[level][y[inside],x[inside],0 if short=='u' else 1] = vals[inside]*1.94384449244
            finally:
                ec.codes_release(h)


def encode_frame(fields, run, hour):
    uv = {}
    for level in LEVELS:
        a = fields[level]
        if a.shape != (ROWS,COLS,2) or not np.isfinite(a).all() or np.max(np.abs(a))>400:
            raise ValueError(f'incomplete or invalid grid at {level} hPa')
        uv[str(level)] = base64.b64encode(np.rint(a*10).astype('<i2').tobytes()).decode('ascii')
    return dict(version=1, rows=ROWS, cols=COLS, lat0=LAT0, lon0=LON0, step=STEP,
                run=int(run.timestamp()), valid=int((run+dt.timedelta(hours=hour)).timestamp()), uv=uv)


def build(session, run, out):
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for hour in HOURS:
        fields = {p: np.full((ROWS,COLS,2),np.nan,dtype=np.float32) for p in LEVELS}
        # Split Greenwich crossing for NOMADS (0..360 degree convention).
        for left,right in ((345,359.75),(0,40)):
            blob = fetch(session,run,hour,left,right)
            decode(blob,fields,run,hour)
            time.sleep(10)  # NOMADS requests should be spaced out, not parallelized
        obj = encode_frame(fields,run,hour)
        name = f'wind_{run:%Y%m%d%H}_{hour:03}.json'
        (out/name).write_text(json.dumps(obj,separators=(',',':')),encoding='utf-8')
        frames.append({'file':name,'valid':obj['valid']})
    manifest = dict(version=1, source='NOAA/NCEP GFS 0.25°',run=int(run.timestamp()),frames=frames)
    (out/'index.json').write_text(json.dumps(manifest,separators=(',',':')),encoding='utf-8')
    print(f'{run:%Y-%m-%d %HZ}: {len(frames)} complete frames, {ROWS}x{COLS} grid')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--out',type=pathlib.Path,required=True); p.add_argument('--published-run',type=int,default=0)
    args = p.parse_args()
    now = dt.datetime.now(UTC)
    # Give NOMADS about four hours to finish a cycle; use older run on delay.
    available = now-dt.timedelta(hours=4)
    run = available.replace(hour=available.hour//6*6,minute=0,second=0,microsecond=0)
    session = requests.Session(); session.headers['User-Agent']='AirBrief-wind/1.0 (scheduled GFS subset)'
    for attempt in range(2):
        if run.timestamp() <= args.published_run:
            print('No newer run available; keeping previous publication.'); return
        try:
            # Never publish a partial grid. Temp dir on same filesystem; manifest written last.
            args.out.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
                staged=pathlib.Path(temp); build(session,run,staged)
                args.out.mkdir(parents=True,exist_ok=True)
                for f in staged.iterdir():
                    if f.name!='index.json': f.replace(args.out/f.name)
                (staged/'index.json').replace(args.out/'index.json')
            return
        except (requests.RequestException, ValueError, RuntimeError) as e:
            print(f'Run {run:%Y%m%d%H} unavailable: {e}',flush=True)
            run-=dt.timedelta(hours=6)
            if attempt==0: time.sleep(10)
    raise SystemExit('No complete new GFS run; previous branch remains unchanged.')

if __name__=='__main__': main()
