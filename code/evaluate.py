"""Baselines, event-wise evaluation, ablation and sensitivity tables (notebook sections 9 and 10).

Reads   <cache>/dataset.npz, <cache>/events_tmp.pkl and the 20 <cache>/pred_*.npz files from sidnet.py
Writes  <out>/table_*.csv, <out>/summary_numbers.json, <cache>/eval.pkl (used by make_figures.py)
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import IsolationForest

import sidnet

ROOT = Path(__file__).resolve().parents[1]
HZ = sidnet.HZ
HOURS = [3 * h for h in HZ]
FULL = 'Full: + ice temperature (TCN)'
REF = 'Reference: wind + strain (TCN)'
WIND = 'Wind only (TCN)'
NOPRE = 'Full, no pre-training'
PERSIST = 'Persistence (strain threshold)'

# Runs behind the published tables. The reference ablation has seeds 0 and 2 only: the original
# session recorded no result for WS_nopre seed 1, and the article reports two seeds for that row.
SEEDS = {'W_pre': (0, 1, 2, 3, 4), 'WS_pre': (0, 1, 2, 3, 4), 'WST_pre': (0, 1, 2, 3, 4),
         'WST_nopre': (0, 1, 2), 'WS_nopre': (0, 2)}


def pred_path(cache, tag, seed):
    return cache / f'pred_{tag}_s{seed}.npz'


def load_models(cache, tag):
    out = []
    for s in SEEDS[tag]:
        with np.load(pred_path(cache, tag, s)) as z:
            out.append((z['MU'].astype(np.float32), z['SD'].astype(np.float32)))
    return out


def net(x, minn=10):
    """Network score: mean over triangles, NaN where fewer than minn are valid."""
    n = np.isfinite(x).sum(0)
    s = np.nanmean(x, 0)
    s[n < minn] = np.nan
    return s


def starts(score, thr):
    """Alarm starts: upward crossings of the threshold."""
    a = np.nan_to_num(score, nan=-np.inf) > thr
    st = a.copy()
    st[1:] &= ~a[:-1]
    return np.where(st)[0]


def ev_from_starts(st, events):
    """Warned 24 to 6 h ahead, detected at onset or one step before; alarms up to 24 h after are neutral."""
    w = np.zeros(len(events), bool)
    dt = np.zeros(len(events), bool)
    lead = np.full(len(events), np.nan)
    used = np.zeros(len(st), bool)
    for i, e in enumerate(events):
        a = (st >= e - 8) & (st <= e - 2)
        b = (st >= e - 1) & (st <= e)
        n = (st > e) & (st <= e + 8)
        if a.any():
            w[i] = True
            lead[i] = (e - st[a].min()) * 3
        elif b.any():
            dt[i] = True
        used |= a | b | n
    return w, dt, lead, int((~used).sum())


def pick(G, budget):
    """Index of the threshold that warns most events within the false-alarm budget."""
    f = G['W'].mean(1)
    ok = G['FA'] <= budget
    if not ok.any():
        return 0.0, -1
    k = np.where(ok)[0][f[ok].argmax()]
    return f[k], k


def auc_g(G, idx=None, maxfa=10):
    W = G['W'] if idx is None else G['W'][:, idx]
    f = W.mean(1)
    return float(np.mean([f[G['FA'] <= x].max() if (G['FA'] <= x).any() else 0 for x in np.linspace(0, maxfa, 101)]))


def auroc(s, y):
    k = np.isfinite(s)
    s = s[k]
    y = y[k]
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    r = pd.Series(s).rank().values
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def mean_ci(v):
    return [float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


class Evaluation:
    def __init__(s, cache):
        s.cache = cache
        s.D = sidnet.Data(str(cache))
        s.d = s.D.d
        s.TG = s.d['TG']
        s.NT = s.D.NT
        s.ev = s.d['ev']
        s.tr, s.te = s.D.tr, s.D.te
        s.logc = np.log(s.d['c_in'])
        s.ev_te = s.ev[s.te[s.ev]]
        s.te_idx = np.where(s.te)[0]
        s.months = s.te.sum() / 8 / 30.4
        # observed value at each horizon: (triangle, time, horizon)
        s.Y = np.stack([np.concatenate([s.TG[:, h:], np.full((200, h), np.nan)], 1) for h in HZ], 2)
        # The published chance levels come from the second evaluation pass of the notebook. Its first pass
        # (7 methods x 2 budgets x 2000 shifts) had already advanced this generator, so skip those draws.
        s.rng = np.random.default_rng(1)
        for _ in range(7 * 2 * 2000):
            s.shift(s.rng)
        print('test events', len(s.ev_te), 'test steps', s.te.sum(), 'months', round(s.months, 2))

    def shift(s, rng):
        return rng.integers(8, len(s.te_idx) - 8)

    def shifted(s, st, rng):
        """Alarm starts moved circularly in time within the test period."""
        return np.sort((st - s.te_idx[0] + s.shift(rng)) % len(s.te_idx) + s.te_idx[0])

    # ------------------------------------------------------------ forecasts
    def risk(s, MU, SD):
        """Forecast risk per triangle-step: largest exceedance probability over 6, 12 and 24 h."""
        return np.nanmax(1 - norm.cdf((s.logc - MU[:, :, 1:]) / SD[:, :, 1:]), axis=2)

    def nll(s, MU, SD):
        return 0.5 * (np.log(SD ** 2) + (s.Y - MU) ** 2 / SD ** 2) + 0.5 * np.log(2 * np.pi)

    def skill(s, MU, SD):
        L = s.nll(MU, SD)
        nl = [np.nanmean(L[:, s.te, j]) for j in range(4)]
        cor = []
        for j in range(4):
            a = MU[:, s.te, j].ravel()
            b = s.Y[:, s.te, j].ravel()
            k = np.isfinite(a) & np.isfinite(b)
            cor.append(np.corrcoef(a[k], b[k])[0, 1])
        return np.array(nl), np.array(cor)

    def baselines(s):
        """Data-only network scores, and the linear-regression forecast."""
        TG, NT, D = s.TG, s.NT, s.D
        S = {PERSIST: net(TG), 'Wind-speed threshold': s.d['WF'][:, 2].copy()}
        a_all, t_all = np.where(D.okw)
        idx = t_all[:, None] + np.arange(-7, 1)[None, :]  # last 8 steps
        n = len(a_all)
        Xf = np.hstack([D.ST.numpy()[a_all[:, None], idx][:, :, [0, 1, 2, 4]].reshape(n, -1),
                        D.WF.numpy()[idx].reshape(n, -1), np.ones((n, 1))])
        Y = np.stack([np.where(t_all + h < NT, TG[a_all, np.minimum(t_all + h, NT - 1)], np.nan) for h in HZ], 1)
        trm = s.tr[t_all]
        MU = np.full((200, NT, 4), np.nan, np.float32)
        SD = MU.copy()
        for j in range(4):
            m = trm & np.isfinite(Y[:, j])
            A = Xf[m]
            w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ Y[m, j])
            p = Xf @ w
            MU[a_all, t_all, j] = p
            SD[a_all, t_all, j] = np.std(Y[m, j] - p[m])
        S['Linear regression'] = net(s.risk(MU, SD))
        iso = IsolationForest(n_estimators=200, random_state=0).fit(Xf[trm][:, :-1])
        sc = np.full((200, NT), np.nan)
        sc[a_all, t_all] = -iso.score_samples(Xf[:, :-1])
        S['Isolation Forest'] = net(sc)
        return S, (MU, SD)

    def load_and_score(s):
        R = {}
        models = {}
        for tag, name in (('W_pre', WIND), ('WS_pre', REF), ('WST_pre', FULL), ('WST_nopre', NOPRE)):
            ms = load_models(s.cache, tag)
            models[name] = ms
            rs = [s.risk(mu, sd) for mu, sd in ms]
            sk = [s.skill(mu, sd) for mu, sd in ms]
            R[name] = dict(n=len(ms), score=net(np.mean(rs, 0)), seed_scores=[net(r) for r in rs],
                           nll=np.array([k[0] for k in sk]), cor=np.array([k[1] for k in sk]))
        return R, models

    # ------------------------------------------------------------ event-wise warning
    def grid_eval(s, score, events=None):
        events = s.ev_te if events is None else events
        W, FA, ST = [], [], []
        for q in np.unique(np.nanquantile(score[s.te], np.linspace(0.5, 0.995, 100))):
            st = starts(score, q)
            st = st[s.te[st]]
            w, _, _, fa = ev_from_starts(st, events)
            W.append(w)
            FA.append(fa / s.months)
            ST.append(st)
        return dict(W=np.array(W), FA=np.array(FA), ST=ST)

    def random_rate(s, st, events, rng, n):
        """Chance level: fraction warned by the same alarms shifted in time (mean, 95th percentile)."""
        v = [ev_from_starts(s.shifted(st, rng), events)[0].mean() for _ in range(n)]
        return float(np.mean(v)), float(np.percentile(v, 95))

    def warning_table(s, S, R):
        # the order matters: random_rate draws from one shared generator
        order = [FULL, REF, WIND, NOPRE, 'Linear regression', PERSIST, 'Isolation Forest', 'Wind-speed threshold']
        rows = []
        G = {}
        for name in order:
            g = G[name] = s.grid_eval(S[name])
            row = dict(method=name, auc10=auc_g(g))
            for B in (4, 8):
                f, k = pick(g, B)
                st = g['ST'][k]
                w, dt, lead, fa = ev_from_starts(st, s.ev_te)
                rm, r95 = s.random_rate(st, s.ev_te, s.rng, 2000)
                row.update({f'warned@{B}': f, f'detected@{B}': dt.mean(), f'fa@{B}': fa / s.months,
                            f'lead@{B}': np.nanmedian(lead) if w.any() else np.nan,
                            f'rand@{B}': rm, f'rand95@{B}': r95})
            if name in R:
                a = [auc_g(s.grid_eval(x)) for x in R[name]['seed_scores']]
                row.update(auc10_seed_mean=np.mean(a), auc10_seed_sd=np.std(a), seeds=R[name]['n'])
            rows.append(row)
        return pd.DataFrame(rows), G

    def full_minus_reference(s, G, models):
        """Paired bootstrap over events, then a 7-day block bootstrap of the NLL difference."""
        rb = np.random.default_rng(2)
        n = len(s.ev_te)
        best = {(m, B): G[m]['W'][pick(G[m], B)[1]] for m in (FULL, REF) for B in (4, 8)}
        d4, d8, da = [], [], []
        for _ in range(4000):
            idx = rb.integers(0, n, n)
            d8.append(best[FULL, 8][idx].mean() - best[REF, 8][idx].mean())
            d4.append(best[FULL, 4][idx].mean() - best[REF, 4][idx].mean())
            da.append(auc_g(G[FULL], idx) - auc_g(G[REF], idx))
        out = dict(d8=mean_ci(d8), d4=mean_ci(d4), dauc=mean_ci(da))

        def stepnll(ms):
            return np.mean([np.nanmean(s.nll(mu, sd), axis=(0, 2)) for mu, sd in ms], 0)

        dd = stepnll(models[FULL])[s.te] - stepnll(models[REF])[s.te]
        nb = len(dd) // 56
        blocks = [dd[i * 56:(i + 1) * 56] for i in range(nb)]
        bs = [np.nanmean(np.concatenate([blocks[i] for i in rb.integers(0, nb, nb)])) for _ in range(4000)]
        out['dnll'] = [float(np.nanmean(dd)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        return out

    def auroc_table(s, S, methods):
        """Step-level AUROC for warning windows and for detection, with 7-day block bootstrap intervals."""
        ywarn = np.zeros(s.NT, bool)
        ydet = np.zeros(s.NT, bool)
        for e in s.ev:
            ywarn[max(e - 8, 0):e - 1] = True
            ydet[max(e - 1, 0):e + 1] = True
        rb = np.random.default_rng(3)
        idx = s.te_idx
        nb = len(idx) // 56
        bl = [idx[i * 56:(i + 1) * 56] for i in range(nb)]

        def ci(x, y):
            v = []
            for _ in range(2000):
                ii = np.concatenate([bl[j] for j in rb.integers(0, nb, nb)])
                v.append(auroc(x[ii], y[ii]))
            return auroc(x[idx], y[idx]), np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)

        rows = []
        for name in methods:
            a = ci(S[name], ywarn)
            b = ci(S[name], ydet)
            rows.append(dict(method=name, auroc_warn=a[0], warn_lo=a[1], warn_hi=a[2],
                             auroc_det=b[0], det_lo=b[1], det_hi=b[2]))
        return pd.DataFrame(rows), float(ywarn[s.te].mean())

    # ------------------------------------------------------------ tables
    def skill_table(s, R, LR):
        def cols(nl, co):
            return {**{f'nll_{h}h': nl[j] for j, h in enumerate(HOURS)}, **{f'r_{h}h': co[j] for j, h in enumerate(HOURS)}}

        rows = [dict(method=m, seeds=v['n'], **cols(v['nll'].mean(0), v['cor'].mean(0)),
                     nll_mean=v['nll'].mean(), nll_seed_sd=v['nll'].mean(1).std()) for m, v in R.items()]
        resid = [np.nanstd((s.Y[:, :, j] - s.TG)[:, s.tr]) for j in range(4)]
        MUp = np.repeat(s.TG[:, :, None], 4, 2)
        MUp[~s.D.okw] = np.nan
        SDp = np.broadcast_to(np.array(resid, np.float32), MUp.shape).copy()
        for m, (mu, sd) in (('Persistence', (MUp, SDp)), ('Linear regression', LR)):
            nl, co = s.skill(mu, sd)
            rows.append(dict(method=m, seeds=1, **cols(nl, co), nll_mean=nl.mean(), nll_seed_sd=np.nan))
        return pd.DataFrame(rows)

    def ablation_table(s):
        rows = []
        for tag, name in (('WS_pre', 'Reference, pre-trained'), ('WS_nopre', 'Reference, no pre-training'),
                          ('WST_pre', 'Full, pre-trained'), ('WST_nopre', 'Full, no pre-training')):
            for seed, (mu, sd) in zip(SEEDS[tag], load_models(s.cache, tag)):
                nl, co = s.skill(mu, sd)
                rows.append(dict(model=name, seed=seed, nll=nl.mean(), r3=co[0], r24=co[3]))
        return pd.DataFrame(rows)

    def sensitivity_table(s, S, frac, nv):
        """Warning result at 8 false alarms per month for three versions of the event rule."""
        rg = np.random.default_rng(5)
        rows = []
        for thr in (0.02, 0.05, 0.10):
            e = []
            last = -99
            for t in np.where((frac > thr) & (nv >= 10))[0]:
                if t - last > 8:
                    e.append(t)
                last = t
            e = np.array(e)
            evs = e[s.te[e]]
            rule = f'>{int(thr * 100)}%'
            res = {}
            for nm, key in (('Persistence', PERSIST), ('Reference TCN', REF), ('Full TCN', FULL)):
                g = s.grid_eval(S[key], evs)
                f, k = pick(g, 8)
                if k < 0:
                    raise RuntimeError(f'{nm}: no threshold within 8 false alarms per month for rule {rule}')
                cm, c95 = s.random_rate(g['ST'][k], evs, rg, 1000)
                res[nm] = g['W'][k]
                rows.append(dict(rule=rule, n_events=len(evs), method=nm, warned=f, chance_mean=cm, chance_p95=c95,
                                 fa_per_month=g['FA'][k]))
            a, b = res['Full TCN'], res['Reference TCN']
            dd = []
            for _ in range(4000):
                i = rg.integers(0, len(evs), len(evs))
                dd.append(a[i].mean() - b[i].mean())
            # for this row the two chance columns hold the 95% bootstrap interval of the difference
            rows.append(dict(rule=rule, n_events=len(evs), method='Full minus reference', warned=a.mean() - b.mean(),
                             chance_mean=np.percentile(dd, 2.5), chance_p95=np.percentile(dd, 97.5),
                             fa_per_month=np.nan))
        return pd.DataFrame(rows)

    def data_ranges(s):
        """Train/test shift numbers quoted in the text."""
        out = {}
        for nm, m in (('train', s.tr), ('test', s.te)):
            up = np.nanmean(s.d['THF'][:, m, 0], 0)
            out[f'thermal_{nm}_range'] = [float(np.nanmin(up)), float(np.nanmax(up))]
        X = np.exp(s.TG)
        out['tot_median_train_test'] = [float(np.nanmedian(X[:, m])) for m in (s.tr, s.te)]
        out['exceed_rate_train_test'] = [float(np.nanmean(X[:, m] > s.d['c_in'])) for m in (s.tr, s.te)]
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', type=Path, default=ROOT / '.cache')
    ap.add_argument('--out', type=Path, default=ROOT / 'reproduced')
    a = ap.parse_args()
    needed = [a.cache / 'dataset.npz', a.cache / 'events_tmp.pkl']
    needed += [pred_path(a.cache, tag, seed) for tag, seeds in SEEDS.items() for seed in seeds]
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        sys.exit(f'Missing in {a.cache}: ' + ', '.join(missing))
    a.out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings('ignore')  # all-NaN slices are expected outside valid windows

    e = Evaluation(a.cache)
    S, LR = e.baselines()
    R, models = e.load_and_score()
    S.update({k: v['score'] for k, v in R.items()})

    T, G = e.warning_table(S, R)
    out = e.full_minus_reference(G, models)
    A, base_rate = e.auroc_table(S, T.method)
    T = T.merge(A, on='method')
    SK = e.skill_table(R, LR)

    pre = R[FULL]['nll'][:3].mean(1)  # paired seeds 0 to 2
    nop = R[NOPRE]['nll'].mean(1)
    out['pre_minus_nopre_nll'] = [float((pre - nop).mean()), *(pre - nop).round(4).tolist()]
    out['nll_full_seeds'] = R[FULL]['nll'].mean(1).round(4).tolist()
    out['nll_ref_seeds'] = R[REF]['nll'].mean(1).round(4).tolist()
    out['base_rate_warn_window'] = base_rate
    out['n_test_events'] = int(len(e.ev_te))
    out['months'] = float(e.months)
    out.update(e.data_ranges())

    E = pd.read_pickle(a.cache / 'events_tmp.pkl')
    AB = e.ablation_table()
    SE = e.sensitivity_table(S, E['frac'], E['nv'])

    T.round(4).to_csv(a.out / 'table_event_warning.csv', index=False)
    SK.round(4).to_csv(a.out / 'table_forecast_skill.csv', index=False)
    AB.round(4).to_csv(a.out / 'table_pretraining_ablation.csv', index=False)
    SE.round(3).to_csv(a.out / 'table_sensitivity_event_rule.csv', index=False)
    (a.out / 'summary_numbers.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    pd.to_pickle(dict(T=T, SK=SK, S=S, cor={k: v['cor'] for k, v in R.items()}, te=e.te, ev_te=e.ev_te),
                 a.cache / 'eval.pkl')

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', None)
    for t in (T, SK, AB, SE):
        print(t.round(3).to_string(index=False), end='\n\n')
    print('written to', a.out)


if __name__ == '__main__':
    main()
