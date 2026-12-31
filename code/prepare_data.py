"""Build the model dataset and event catalogue from the raw downloads (notebook sections 1 to 6).

Reads   <data>/mosaic_dn_buoys.txt.gz, <data>/mosaic_simba_era5.txt.gz
Writes  <cache>/strain.pkl, <cache>/events_tmp.pkl, <cache>/dataset.npz, <out>/event_catalogue.csv
"""
import argparse
import gzip
import io
import itertools
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R_EARTH = 6371.0  # km
BUOY_SPLIT_SEED = 20261231
TRIANGLE_SAMPLE_SEED = 7
DT = 3 * 3600.0  # grid step, s


def read_bundle(path):
    """Return {file name: text} for a bundle separated by '#FILE <name>' lines."""
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        text = f.read()
    parts = re.split(r'^#FILE (.+)\n', text, flags=re.M)[1:]
    return dict(zip(parts[::2], parts[1::2]))


def proj(lat, lon):
    """Lambert azimuthal equal-area about the pole (km)."""
    r = 2 * R_EARTH * np.sin(np.radians(90 - lat) / 2)
    lam = np.radians(lon)
    return r * np.sin(lam), -r * np.cos(lam)


def seconds(times):
    return times.astype('datetime64[s]').astype(float)


# ---------------------------------------------------------------- 1. buoy tracks
def load_buoys(path):
    rows = []
    for name, body in read_bundle(path).items():
        if 'summary' in name or 'buoy_list' in name:
            continue
        df = pd.read_csv(io.StringIO(body), parse_dates=['datetime'])
        df['buoy'] = name[:-4]
        rows.append(df)
    raw = pd.concat(rows, ignore_index=True)
    print(raw.buoy.nunique(), 'tracks', len(raw), 'rows', raw.datetime.min(), raw.datetime.max())
    return raw


# ---------------------------------------------------------------- 2. clean and grid
def clean(g):
    """Remove spikes: points reached and left at more than 1.5 m/s."""
    for _ in range(3):
        t = seconds(g.datetime.values)
        x = g.x.values * 1e3
        y = g.y.values * 1e3
        d = np.hypot(np.diff(x), np.diff(y)) / np.maximum(np.diff(t), 1)
        bad = np.zeros(len(g), bool)
        bad[1:-1] = (d[:-1] > 1.5) & (d[1:] > 1.5)
        bad[0] = d[0] > 1.5 if len(d) else False
        bad[-1] = d[-1] > 1.5 if len(d) else False
        if not bad.any():
            break
        g = g[~bad]
    return g


def grid_buoys(raw):
    raw = raw[(raw.datetime >= '2019-10-01') & (raw.datetime < '2020-06-01')]
    raw = raw.drop_duplicates(['buoy', 'datetime']).sort_values(['buoy', 'datetime'])
    raw['x'], raw['y'] = proj(raw.latitude.values, raw.longitude.values)
    n0 = len(raw)
    raw = pd.concat([clean(g) for _, g in raw.groupby('buoy')])
    print('rows', n0, '->', len(raw), 'removed', n0 - len(raw))
    grid = pd.date_range('2019-10-01', '2020-05-31 21:00', freq='3h')
    gt = seconds(grid.values)
    X = {}
    Y = {}
    for b, g in raw.groupby('buoy'):
        t = seconds(g.datetime.values)
        if len(t) < 50:
            continue
        xi = np.interp(gt, t, g.x.values)
        yi = np.interp(gt, t, g.y.values)
        # keep a grid point only if there is a real fix within 1.5 h
        idx = np.searchsorted(t, gt)
        lo = np.clip(idx - 1, 0, len(t) - 1)
        hi = np.clip(idx, 0, len(t) - 1)
        near = np.minimum(np.abs(gt - t[lo]), np.abs(t[hi] - gt)) <= 1.5 * 3600
        ok = near & (gt >= t[0]) & (gt <= t[-1])
        xi[~ok] = np.nan
        yi[~ok] = np.nan
        if ok.sum() >= 8 * 20:
            X[b] = xi
            Y[b] = yi
    bu = sorted(X)
    print('buoys on grid', len(bu))
    return bu, np.array([X[b] for b in bu]), np.array([Y[b] for b in bu]), grid


# ---------------------------------------------------------------- 4. position noise
def roughness(Xa, Ya):
    """Median change of 3-h displacement relative to the network (m)."""
    dx = np.diff(Xa * 1e3, axis=1)
    dy = np.diff(Ya * 1e3, axis=1)
    rx = dx - np.nanmedian(dx, 0)
    ry = dy - np.nanmedian(dy, 0)
    return np.nanmedian(np.hypot(np.diff(rx, axis=1), np.diff(ry, axis=1)), 1)


# ---------------------------------------------------------------- 5. triangles, strain, events
def triangles(ids, Xa, Ya):
    valid = ~np.isnan(Xa)
    out = []
    for i, j, k in itertools.combinations(ids, 3):
        v = valid[i] & valid[j] & valid[k]
        if v.sum() < 240:
            continue
        xs = np.stack([Xa[i], Xa[j], Xa[k]])
        ys = np.stack([Ya[i], Ya[j], Ya[k]])
        a = np.hypot(xs[0] - xs[1], ys[0] - ys[1])
        b = np.hypot(xs[1] - xs[2], ys[1] - ys[2])
        c = np.hypot(xs[0] - xs[2], ys[0] - ys[2])
        s = np.sort(np.stack([a, b, c]), 0)
        cosA = (s[1] ** 2 + s[2] ** 2 - s[0] ** 2) / (2 * s[1] * s[2])
        ang = np.degrees(np.arccos(np.clip(cosA, -1, 1)))
        good = v & (s[0] >= 3.5) & (s[2] <= 30) & (ang >= 25)
        if good.sum() >= 240:
            out.append((i, j, k, good))
    return out


def strain(xkm, ykm, good, dt=DT, sx=2.0):
    """Strain rates (per day) of one triangle from 3 x time vertex positions in km."""
    xs = xkm * 1e3
    ys = ykm * 1e3
    u = (xs[:, 1:] - xs[:, :-1]) / dt
    v = (ys[:, 1:] - ys[:, :-1]) / dt
    xm = (xs[:, 1:] + xs[:, :-1]) / 2
    ym = (ys[:, 1:] + ys[:, :-1]) / 2
    A = 0.5 * ((xm[1] - xm[0]) * (ym[2] - ym[0]) - (xm[2] - xm[0]) * (ym[1] - ym[0]))

    def dd(f, coord, sign):  # line-integral gradient around the triangle
        s = 0
        for p, q in ((0, 1), (1, 2), (2, 0)):
            s = s + (f[p] + f[q]) * (coord[q] - coord[p])
        return sign * s / (2 * A)

    ux = dd(u, ym, 1)
    uy = dd(u, xm, -1)
    vx = dd(v, ym, 1)
    vy = dd(v, xm, -1)
    div = ux + vy
    shr = np.sqrt((ux - vy) ** 2 + (uy + vx) ** 2)
    tot = np.sqrt(div ** 2 + shr ** 2)
    side = np.sqrt(4 * np.abs(A) / np.sqrt(3))
    err = 2 * np.sqrt(2) * sx / (side * dt)
    g = good[1:] & good[:-1]
    out = [a * 86400 for a in (div, shr, tot, err)]
    for a in out:
        a[~g] = np.nan
    return out + [side / 1e3, xm.mean(0) / 1e3, ym.mean(0) / 1e3]


def check_strain():
    """Analytic tests on a synthetic equilateral triangle."""
    a = 10.0
    base = np.array([[0, 0], [a, 0], [a / 2, a * np.sqrt(3) / 2]])
    for name, F, want in (
        ('pure divergence 1e-3/step', np.array([[5e-4, 0], [0, 5e-4]]), (1e-3, 0)),
        ('pure shear 1e-3/step', np.array([[0, 1e-3], [0, 0]]), (0, 1e-3)),
    ):
        P = np.array([base @ (np.eye(2) + F * t).T for t in range(6)])  # time, vertex, xy
        d, s, *_ = strain(P[:, :, 0].T, P[:, :, 1].T, np.ones(6, bool), dt=1.0)
        got = (d[0] / 86400, s[0] / 86400)
        print(name, 'div', np.round(got[0], 6), 'shr', np.round(got[1], 6))
        if not np.allclose(got, want, rtol=0, atol=1e-6):
            raise RuntimeError(f'analytic strain test failed: {name}')


def merge_onsets(frac, nv, thr):
    """Network events: steps where more than thr of label triangles start exceeding, merged within 24 h."""
    ev = []
    last = -99
    for t in np.where((frac > thr) & (nv >= 10))[0]:
        if t - last > 8:
            ev.append(t)
        last = t
    return np.array(ev)


def strain_and_events(bu, Xa, Ya, grid0):
    rough = roughness(Xa, Ya)
    keep = [i for i in range(len(bu)) if np.isfinite(rough[i]) and rough[i] <= 75]
    print('buoys kept', len(keep), 'of', len(bu))
    perm = np.random.default_rng(BUOY_SPLIT_SEED).permutation(keep)
    lab = sorted(perm[:len(keep) // 2])
    inp = sorted(perm[len(keep) // 2:])
    S = {}
    for nm, ids in (('input', inp), ('label', lab)):
        rows = []
        for i, j, k, good in triangles(ids, Xa, Ya):
            d, s, t, e, side, cx, cy = strain(Xa[[i, j, k]], Ya[[i, j, k]], good)
            rows.append(dict(ids=(i, j, k), div=d, shr=s, tot=t, err=e, side=np.nanmedian(side), cx=cx, cy=cy))
        S[nm] = rows
        T = np.array([r['tot'] for r in rows])
        print(nm, 'triangles', len(rows), 'median side', round(np.median([r['side'] for r in rows]), 1),
              'tot pct 50/90/97/99', np.round(np.nanpercentile(T, [50, 90, 97, 99]), 3))
    grid = grid0[1:]

    labT = np.array([r['tot'] for r in S['label']])
    labE = np.array([r['err'] for r in S['label']])
    c = np.nanpercentile(labT[:, grid < '2020-02-01'], 97)  # event level from training months only
    ex = (labT > c) & (labT > 3 * labE)
    on = np.zeros_like(ex)
    for i in range(ex.shape[0]):
        v = np.isfinite(labT[i])
        for t in np.where(ex[i])[0]:
            if t >= 8 and v[t - 8:t].sum() >= 6 and not ex[i, t - 8:t].any():
                on[i, t] = True
    nv = np.isfinite(labT).sum(0)
    frac = on.sum(0) / np.maximum(nv, 1)
    print('c', round(c, 4), 'triangle onsets', on.sum())
    for thr in (0, 0.02, 0.05, 0.10):
        print('frac>', thr, 'events', len(merge_onsets(frac, nv, thr)))
    return dict(S=S, inp=inp, lab=lab, bu=bu, grid=grid), dict(c=c, on=on, frac=frac, nv=nv)


# ---------------------------------------------------------------- 3. thermistor chains and ERA5
def load_simba_era5(path):
    files = read_bundle(path)
    era = pd.read_csv(io.StringIO(files['era5_openmeteo_centre.csv']), parse_dates=['time'])
    simba = {}
    for k, body in files.items():
        if k.startswith('era5'):
            continue
        tag, bid, _ = k.split('_')
        table = body.split('*/\n', 1)[1]  # drop the PANGAEA header
        simba.setdefault(bid, {})[tag] = pd.read_csv(io.StringIO(table), sep='\t')
    print('era5', era.shape, 'chains', len(simba))
    return era, simba


# ---------------------------------------------------------------- 6. features and windows
def thermal_features(simba, gt):
    """Six features per chain on its own times, then last observation on the 3-h grid with its age."""
    TH = {}
    for bid, s in simba.items():
        if 'iface' not in s or len(s['temp']) < 100:
            continue
        T = s['temp']
        tm = pd.to_datetime(T['Date/Time'])
        A = T[[c for c in T.columns if 'Thermistor' in c]].values.astype(float)
        iface = s['iface']
        ti = pd.to_datetime(iface['Date/Time'])

        def interface(col):
            z = pd.Series(iface[col].values, index=ti).rolling(9, min_periods=1, center=True).median().ffill().bfill()
            return z[~z.index.duplicated()].reindex(tm, method='nearest').values

        si = interface('Thermistor snow/ice IF')
        bi = interface('Thermistor ice/oce IF')
        f = np.full((len(T), 6), np.nan)
        for n in range(len(T)):
            if not (np.isfinite(si[n]) and np.isfinite(bi[n]) and bi[n] - si[n] >= 10):
                continue
            z = si[n] - 1 + np.array([.125, .375, .625, .875]) * (bi[n] - si[n])
            zi = np.clip(np.round(z).astype(int), 0, A.shape[1] - 1)
            v = np.array([np.nanmean(A[n, max(k - 1, 0):k + 2]) for k in zi])
            f[n, :4] = v
            f[n, 4] = (v[0] - v[1]) / ((zi[1] - zi[0]) * 0.02)  # upper-ice gradient, degC per m
        up = pd.Series(f[:, 0], index=tm)
        prev = up[~up.index.duplicated()].reindex(tm - pd.Timedelta('24h'), method='nearest',
                                                  tolerance=pd.Timedelta('4h')).values
        f[:, 5] = f[:, 0] - prev
        ok = np.isfinite(f[:, :5]).all(1) & (np.abs(f[:, :4]) < 60).all(1)
        f[~np.isfinite(f)] = 0
        tsec = seconds(tm.values)[ok]
        f = f[ok]
        x, y = proj(T['Latitude'].values[ok], T['Longitude'].values[ok])
        idx = np.searchsorted(tsec, gt, side='right') - 1
        has = idx >= 0
        last = np.clip(idx, 0, None)
        age = np.where(has, (gt - tsec[last]) / 3600, np.nan)
        good = has & (age <= 12)
        TH[bid] = dict(F=np.where(good[:, None], f[last], np.nan), age=np.where(good, age, np.nan),
                       x=np.where(good, x[last], np.nan), y=np.where(good, y[last], np.nan))
    chains = sorted(TH)
    print('chains used', len(chains), chains)
    return [np.stack([TH[c][k] for c in chains]) for k in ('F', 'age', 'x', 'y')]


def wind_features(era, grid):
    """3-hour means ending at grid time."""
    era = era.set_index('time')
    th = np.radians(era.wd)
    era['u'] = -era.ws * np.sin(th)
    era['v'] = -era.ws * np.cos(th)
    e3 = era[['u', 'v', 'ws', 'mslp', 't2m']].rolling(3).mean().reindex(grid)
    du = np.degrees(np.arctan2(e3.v, e3.u))
    dch = np.abs((du.diff() + 180) % 360 - 180)
    WF = np.column_stack([e3.u, e3.v, e3.ws, dch, e3.mslp.diff(), e3.t2m])
    WF[~np.isfinite(WF)] = 0
    return WF


def build_dataset(P, E, era, simba, cache, out):
    grid = P['grid']
    NT = len(grid)
    gt = seconds(grid.values)
    THF, THA, THX, THY = thermal_features(simba, gt)
    WF = wind_features(era, grid)
    c, frac, nv = E['c'], E['frac'], E['nv']
    ev = merge_onsets(frac, nv, 0.05)

    inp = P['S']['input']
    sel = np.sort(np.random.default_rng(TRIANGLE_SAMPLE_SEED).choice(len(inp), 200, replace=False))
    ST = np.full((200, NT, 5), 0.0, np.float32)
    TG = np.full((200, NT), np.nan, np.float32)
    CX = np.zeros((200, NT))
    CY = np.zeros((200, NT))
    for a, k in enumerate(sel):
        r = inp[k]
        v = np.isfinite(r['tot'])
        logtot = np.log(np.maximum(r['tot'], 1e-4))
        ST[a, :, 0] = np.where(v, r['div'], 0)
        ST[a, :, 1] = np.where(v, r['shr'], 0)
        ST[a, :, 2] = np.where(v, logtot, 0)
        ST[a, :, 3] = np.where(v, r['err'], 0)
        ST[a, :, 4] = v
        TG[a] = np.where(v, logtot, np.nan)
        CX[a] = r['cx']
        CY[a] = r['cy']
    # nearest chain per (triangle, time)
    D = np.sqrt((CX[:, None, :] - THX[None]) ** 2 + (CY[:, None, :] - THY[None]) ** 2)
    D[~np.isfinite(D)] = 1e9
    near = D.argmin(1)
    dist = D.min(1)
    c_in = np.nanpercentile(np.exp(TG[:, grid < '2020-02-01']), 97)
    print('events', len(ev), 'event level label c', round(c, 4), 'input c', round(float(c_in), 4))
    np.savez_compressed(cache / 'dataset.npz', ST=ST, TG=TG, WF=WF.astype(np.float32), THF=THF.astype(np.float32),
                        THA=THA.astype(np.float32), near=near, dist=dist.astype(np.float32), ev=ev, c_label=c,
                        c_in=c_in, gt=gt, frac=frac)
    evd = pd.DataFrame(dict(onset=grid[ev], frac_label_triangles=np.round(frac[ev], 3), n_label_triangles=nv[ev]))
    evd['split'] = np.where(evd.onset < '2020-02-01', 'train',
                            np.where(evd.onset < '2020-03-01', 'val',
                                     np.where(evd.onset < '2020-05-16', 'test', 'after')))
    evd.to_csv(out / 'event_catalogue.csv', index=False)
    print(evd.split.value_counts().to_dict())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=ROOT / 'data')
    ap.add_argument('--cache', type=Path, default=ROOT / '.cache')
    ap.add_argument('--out', type=Path, default=ROOT / 'reproduced')
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings('ignore')  # all-NaN slices are expected where buoys or chains are absent

    check_strain()
    bu, Xa, Ya, grid0 = grid_buoys(load_buoys(a.data / 'mosaic_dn_buoys.txt.gz'))
    P, E = strain_and_events(bu, Xa, Ya, grid0)
    pd.to_pickle(P, a.cache / 'strain.pkl')
    pd.to_pickle(E, a.cache / 'events_tmp.pkl')
    era, simba = load_simba_era5(a.data / 'mosaic_simba_era5.txt.gz')
    build_dataset(P, E, era, simba, a.cache, a.out)


if __name__ == '__main__':
    main()
