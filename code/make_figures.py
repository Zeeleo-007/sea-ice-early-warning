"""Draw the four result figures (notebook section 11).

Reads   <cache>/strain.pkl, <cache>/dataset.npz, <cache>/eval.pkl
Writes  <out>/fig_overview.png, fig_warned.png, fig_skill.png, fig_scores.png
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.lines as ml
import matplotlib.patches as mp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FULL = 'Full: + ice temperature (TCN)'
REF = 'Reference: wind + strain (TCN)'
WIND = 'Wind only (TCN)'
PERSIST = 'Persistence (strain threshold)'

# The notebook took its style from a helper that is not part of this project;
# these settings approximate the published figures.
STYLE = {'font.size': 8, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
         'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'ytick.minor.width': 0.5,
         'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
         'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.06}


def panel_letter(ax, letter, dx):
    ax.text(dx, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', ha='left', va='bottom')


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)


def fig_overview(P, d, path):
    """Season overview: label-triangle deformation and event onsets, wind speed, upper-ice temperature."""
    grid = P['grid']
    lab = np.array([r['tot'] for r in P['S']['label']])
    ev = d['ev']
    med = np.nanmedian(lab, 0)
    p90 = np.nanpercentile(lab, 90, 0)
    up = np.nanmean(d['THF'][:, :, 0], 0)
    ts = pd.Timestamp
    fig, ax = plt.subplots(3, 1, figsize=(7.08, 4.9), sharex=True, layout='constrained',
                           gridspec_kw=dict(height_ratios=[1.5, 1, 1]))
    for a in ax:
        a.axvspan(ts('2019-10-01'), ts('2020-02-01'), color='#4C72B0', alpha=.07, lw=0)
        a.axvspan(ts('2020-02-01'), ts('2020-03-01'), color='#8C8C8C', alpha=.12, lw=0)
        a.axvspan(ts('2020-03-02'), ts('2020-05-16'), color='#DD8452', alpha=.10, lw=0)
    h1, = ax[0].semilogy(grid, p90, color='#9aa7b8', lw=.7)
    h2, = ax[0].semilogy(grid, med, color='#1f3b5c', lw=.9)
    h3 = ax[0].axhline(float(d['c_label']), color='#C44E52', ls='--', lw=.9)
    h4, = ax[0].plot(grid[ev], np.full(len(ev), 2.2), 'v', ms=3.5, color='#C44E52', clip_on=False, ls='')
    ax[0].set_ylim(2e-3, 3)
    ax[0].set_ylabel('Total deformation\n(per day)')
    ax[0].set_yticks([0.01, 0.1, 1])
    ax[0].set_yticklabels(['0.01', '0.1', '1'])
    for x, t in ((ts('2019-12-01'), 'training'), (ts('2020-02-15'), 'validation'), (ts('2020-04-08'), 'test')):
        ax[1].text(x, 19.5, t, ha='center', va='top', fontsize=8, color='#444444')
    ax[1].plot(grid, d['WF'][:, 2], color='#2a7f62', lw=.8)
    ax[1].set_ylabel('Wind speed\n(m/s)')
    ax[1].set_ylim(0, 21)
    ax[1].set_yticks([0, 5, 10, 15, 20])
    ax[2].plot(grid, up, color='#7a5195', lw=.9)
    ax[2].set_ylabel('Upper-ice\ntemperature (\N{DEGREE SIGN}C)')
    ax[2].set_ylim(-18.5, 0)
    ax[2].set_yticks([-15, -10, -5, 0])
    ax[2].xaxis.set_major_locator(mdates.MonthLocator())
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
    ax[2].set_xlim(ts('2019-10-01'), ts('2020-06-01'))
    for a, l in zip(ax, 'abc'):
        panel_letter(a, l, dx=-0.115)
    fig.legend([h1, h2, h3, h4],
               ['90th percentile of label triangles', 'network median', 'event level $c$', 'event onset'],
               loc='outside lower center', ncols=4)
    save(fig, path)


def fig_warned(T, path):
    """Fraction of test events warned at 8 false alarms per month, against time-shifted random alarms."""
    short = {FULL: 'Full TCN\n(wind, strain, ice temp.)', REF: 'Reference TCN\n(wind, strain)', WIND: 'Wind-only TCN',
             'Linear regression': 'Linear regression', PERSIST: 'Persistence\n(strain threshold)',
             'Isolation Forest': 'Isolation Forest', 'Wind-speed threshold': 'Wind-speed threshold'}
    Tm = T[T.method.isin(short)].set_index('method').loc[list(short)]
    fig, ax = plt.subplots(figsize=(3.5, 3.0), layout='constrained')
    y = np.arange(len(Tm))[::-1]
    ax.hlines(y - 0.16, Tm['rand@8'], Tm['rand95@8'], color='#8c8c8c', lw=1.2)
    h2, = ax.plot(Tm['rand@8'], y - 0.16, 'D', ms=4.5, mfc='white', mec='#6B6B6B', ls='')
    for yi, v, cc in zip(y, Tm['warned@8'], ['#C44E52'] + ['#1f3b5c'] * 6):
        ax.plot(v, yi + 0.16, 'o', ms=5.5, color=cc)
    h1, = ax.plot([], [], 'o', ms=5.5, color='#1f3b5c', ls='')
    ax.set_yticks(y)
    ax.set_yticklabels([short[m] for m in Tm.index])
    ax.set_xlim(0, 0.82)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel('Fraction of 30 test events warned')
    ax.set_ylim(-0.6, len(Tm) - 0.4)
    ax.grid(axis='x', color='#e6e6e6', lw=.6)
    ax.set_axisbelow(True)
    fig.legend([h1, h2], ['method', 'random alarms (mean, 95th pct.)'], loc='outside lower center', ncols=2)
    save(fig, path)


def fig_skill(SK, cor, path):
    """Forecast correlation by horizon; error bars are one standard deviation over seeds."""
    spec = [('Linear regression', 'Linear regression', '#8c8c8c', 's', '--'),
            ('Persistence', 'Persistence', '#b08d57', '^', '--'), (REF, 'Reference TCN', '#1f3b5c', 'o', '-'),
            (FULL, 'Full TCN', '#C44E52', 'D', '-'), (WIND, 'Wind-only TCN', '#2a7f62', 'v', '-')]
    fig, ax = plt.subplots(figsize=(3.5, 2.8), layout='constrained')
    xs = np.arange(4)
    SKi = SK.set_index('method')
    hs = []
    for m, lab, cc, mk, ls in spec:
        v = SKi.loc[m, [f'r_{h}h' for h in (3, 6, 12, 24)]].values.astype(float)
        if m in cor:
            ax.errorbar(xs, v, yerr=cor[m].std(0), color=cc, lw=0, elinewidth=.8, capsize=2)
        h, = ax.plot(xs, v, marker=mk, ms=4.5, color=cc, ls=ls, lw=1.2, label=lab)
        hs.append(h)
    ax.set_xticks(xs)
    ax.set_xticklabels(['3', '6', '12', '24'])
    ax.set_xlabel('Forecast horizon (h)')
    ax.set_ylabel('Correlation with observed\nlog deformation')
    ax.set_ylim(-0.03, 0.78)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_xlim(-0.25, 3.25)
    ax.grid(axis='y', color='#e6e6e6', lw=.6)
    ax.set_axisbelow(True)
    fig.legend(hs, [s[1] for s in spec], loc='outside lower center', ncols=2)
    save(fig, path)


def fig_scores(grid, S, te, ev_te, path):
    """Test-period score traces with event onsets and 24 to 6 h warning windows."""
    gg = grid[te]
    fig, ax = plt.subplots(2, 1, figsize=(7.08, 3.6), sharex=True, layout='constrained')
    for a in ax:
        for e in ev_te:
            a.axvspan(grid[e - 8], grid[e - 2], color='#DD8452', alpha=.16, lw=0)
            a.axvline(grid[e], color='#C44E52', lw=.6)
    h1, = ax[0].plot(gg, S[REF][te], color='#1f3b5c', lw=1.0)
    h2, = ax[0].plot(gg, S[FULL][te], color='#C44E52', lw=1.0, ls='--')
    ax[0].set_ylabel('Network forecast\nrisk score $r$')
    ax[0].set_ylim(0, None)
    h3, = ax[1].plot(gg, S[PERSIST][te], color='#b08d57', lw=1.0)
    ax[1].set_ylabel('Network-mean\nlog deformation')
    ax[1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax[1].set_xlim(gg[0], gg[-1])
    fig.legend([h1, h2, h3, ml.Line2D([], [], color='#C44E52', lw=.8), mp.Patch(color='#DD8452', alpha=.3)],
               ['reference TCN', 'full TCN', 'persistence score', 'event onset', 'warning window (24 to 6 h before)'],
               loc='outside lower center', ncols=5)
    for a, l in zip(ax, 'ab'):
        panel_letter(a, l, dx=-0.09)
    save(fig, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', type=Path, default=ROOT / '.cache')
    ap.add_argument('--out', type=Path, default=ROOT / 'reproduced')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings('ignore', category=RuntimeWarning)  # all-NaN slices before the first buoys
    plt.rcParams.update(STYLE)

    P = pd.read_pickle(a.cache / 'strain.pkl')
    E = pd.read_pickle(a.cache / 'eval.pkl')
    with np.load(a.cache / 'dataset.npz') as z:
        d = {k: z[k] for k in ('ev', 'c_label', 'WF', 'THF')}
    fig_overview(P, d, a.out / 'fig_overview.png')
    fig_warned(E['T'], a.out / 'fig_warned.png')
    fig_skill(E['SK'], E['cor'], a.out / 'fig_skill.png')
    fig_scores(P['grid'], E['S'], E['te'], E['ev_te'], a.out / 'fig_scores.png')


if __name__ == '__main__':
    main()
