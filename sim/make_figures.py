r"""
Make every plot of the final presentation from the saved results (no simulation needed).

Run from the sim/ folder (same place as eval_v2.py):
    python make_figures.py
    python make_figures.py --root C:\path\to\sim --out results\figures

Figures are drawn at the size they appear on the slide (fonts are true point sizes).

Inputs (all already in results\):
    eval_v2_20261118_1524  nominal (final Nov 7 models)          eval_v2_20261118_1538  mass x1.2
    eval_v2_20261118_1532  motor delay 20 ms                      eval_v2_20261118_1758  nominal, retrain-2 (DR) models
    eval_v2_20261118_1819  calibrated sim, healthy battery        eval_v2_20261118_1804  calibrated sim, weak battery
    eval_v2_20261118_1808  weak battery, retrain-2 models         sysid_20261118_1607    972-setting calibration grid
    hw_step4_20261109_031721.csv  real flight log                 dqn_25a_sw0.05_prop_s*_2026110*  training curves
    traces\*.csv (optional, from export_traces.py)                -> example trajectories
Output: results\figures\*.png (300 dpi) and results\figures\assets\*.png (small signal pictures for the diagrams)
"""
import argparse
import glob
import json
import os
import numpy as np
import pandas as pd
from figstyle import *

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--root', default=HERE, help='the sim/ folder')
ap.add_argument('--out', default=None)
args = ap.parse_args()
R = os.path.join(args.root, 'results')
OUT = args.out or os.path.join(R, 'figures')
AS = os.path.join(OUT, 'assets')
os.makedirs(AS, exist_ok=True)
EV = dict(nominal='eval_v2_20261118_1524', delay20='eval_v2_20261118_1532', mass12='eval_v2_20261118_1538',
          dr_nominal='eval_v2_20261118_1758', weak='eval_v2_20261118_1804', dr_weak='eval_v2_20261118_1808',
          healthy='eval_v2_20261118_1819')
FINAL = ['dqn_25a_sw0.05_prop_s0_20261107_142302', 'dqn_25a_sw0.05_prop_s1_20261107_174517',
         'dqn_25a_sw0.05_prop_s2_20261107_174607']
LOG = os.path.join(R, 'hw_step4_20261109_031721.csv')
SYSID = os.path.join(R, 'sysid_20261118_1607')
ROLL_C, PITCH_C = '#2F5597', '#70AD47'
setup()


def trials(key):
    t = pd.read_csv(os.path.join(R, EV[key], 'trials.csv'))
    t['ctl'] = np.where(t.controller == 'PID', 'PID', 'DQN')
    return t


def by_seed(t, test, col, level=None):
    """PID value and DQN per-seed values (mean over directions / starts)."""
    s = t[t.test == test]
    if level is not None:
        s = s[s.level == level]
    g = s.groupby('controller')[col].mean()
    return g['PID'], g[[c for c in g.index if c.startswith('DQN')]].values


def out(name):
    return os.path.join(OUT, name)


def seed_bar(ax, x, vals, color, w=0.36, label=None):
    vals = np.atleast_1d(vals).astype(float)
    m = np.nanmean(vals) if np.any(~np.isnan(vals)) else np.nan
    ax.bar(x, 0 if np.isnan(m) else m, w, color=color, label=label, zorder=2)
    if vals.size > 1 and not np.isnan(m):
        ax.errorbar(x, m, yerr=[[m - np.nanmin(vals)], [np.nanmax(vals) - m]], color=INK, lw=0.9, capsize=2.5, zorder=3)
    return m


def tidy(ax, grid='y'):
    ax.grid(axis=grid, color='#E3E3E3', lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def letter(fig, ax, l, dx=-0.07, dy=0.02):
    p = ax.get_position()
    fig.text(p.x0 + dx, p.y1 + dy, l, fontsize=15, fontweight='bold', va='bottom', ha='left')


# ---------------------------------------------------------------- training curve
def fig_training():
    fig, ax = plt.subplots(figsize=(4.9, 2.35))
    C, ts = [], None
    for name in FINAL:
        d = np.load(os.path.join(R, name, 'evaluations.npz'))
        C.append(d['results'].mean(1)); ts = d['timesteps'] / 1e3
    C = np.array(C)
    ax.fill_between(ts, C.min(0), C.max(0), color=DQN, alpha=0.2, lw=0)
    ax.plot(ts, C.mean(0), color=DQN, lw=1.8, label='mean of 3 seeds (band: min–max)')
    ax.axhline(0, color=GREY, lw=0.8, ls=':')
    ax.text(498, 1.2, 'best possible = 0', ha='right', va='bottom', fontsize=10, color=GREY)
    ax.set_ylim(-40, 5); ax.set_xlim(0, 500)
    ax.set_xlabel('training steps (×1000)'); ax.set_ylabel('evaluation return')
    ax.legend(loc='lower right'); tidy(ax)
    save(fig, out('fig_training.png'))


# ---------------------------------------------------------------- headline: DQN relative to PID
def fig_headline():
    t = trials('nominal')
    rows = [('Strict recovery, kick 1000 °/s', 'kick', 'strict_recovery_s', 1000.0, 's'),
            ('Overshoot, kick 1000 °/s', 'kick', 'overshoot', 1000.0, '°'),
            ('Recovery, push 0.5 × τ_ref', 'sustained', 'recovery_s', 0.5, 's'),
            ('Peak tilt during push 0.5', 'sustained', 'max_tilt_during', 0.5, '°'),
            ('Overshoot, initial tilt', 'tilt', 'overshoot', None, '°'),
            ('Recovery, kick 250 °/s', 'kick', 'recovery_s', 250.0, 's'),
            ('Leftover tilt, initial tilt', 'tilt', 'ss_err', None, '°')]
    fig = plt.figure(figsize=(7.3, 4.6))
    ax = fig.add_axes([0.37, 0.13, 0.6, 0.78])
    for i, (lab, test, col, lev, unit) in enumerate(rows):
        p, d = by_seed(t, test, col, lev)
        dm = np.mean(d)
        r = np.log2(max(dm, 1e-3) / max(p, 1e-3))
        rr = float(np.clip(r, -2.2, 2.2))
        c = DQN if r < 0 else PID
        y = len(rows) - 1 - i
        ax.barh(y, rr, 0.62, color=c, zorder=2)
        fmt = (lambda v: f'{v:.2f}') if unit == 's' else (lambda v: f'{v:.1f}')
        ax.text(rr + 0.08 if rr >= 0 else 0.08, y, f'{fmt(p)} → {fmt(dm)} {unit}', va='center', ha='left',
                fontsize=11, color=INK if rr >= 0 else '#555555')
        ax.text(-2.5, y, lab, va='center', ha='right', fontsize=12)
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_xlim(-2.4, 2.4); ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_xticklabels(['≤¼×', '½×', '1×', '2×', '4×'])
    ax.set_yticks([]); ax.spines['left'].set_visible(False)
    ax.set_xlabel('DQN value ÷ PID value  (log scale, lower = better)')
    ax.text(-1.2, len(rows) - 0.35, '← DQN better', color=DQN, ha='center', fontsize=12, fontweight='bold')
    ax.text(1.2, len(rows) - 0.35, 'PID better →', color=PID, ha='center', fontsize=12, fontweight='bold')
    tidy(ax, 'x')
    save(fig, out('fig_headline.png'))


# ---------------------------------------------------------------- size sweep + direction polar (2 x 2)
def fig_sweep():
    t = trials('nominal')
    fig = plt.figure(figsize=(7.3, 5.6))
    axs = [fig.add_axes([0.1, 0.62, 0.36, 0.31]), fig.add_axes([0.6, 0.62, 0.36, 0.31]),
           fig.add_axes([0.1, 0.09, 0.36, 0.31])]
    axp = fig.add_axes([0.6, 0.05, 0.34, 0.34], projection='polar')

    def sweep(ax, test, col, xlab, title, ylab):
        lv = sorted(t[t.test == test].level.unique())
        P, Dm, Dlo, Dhi = [], [], [], []
        for L in lv:
            p, d = by_seed(t, test, col, L)
            P.append(p); Dm.append(np.mean(d)); Dlo.append(np.min(d)); Dhi.append(np.max(d))
        ax.fill_between(lv, Dlo, Dhi, color=DQN, alpha=0.18, lw=0)
        ax.plot(lv, P, 'o-', color=PID, ms=4.5, lw=1.6, label='PID')
        ax.plot(lv, Dm, 'o-', color=DQN, ms=4.5, lw=1.6, label='DQN')
        ax.set_xlabel(xlab); ax.set_ylabel(ylab); ax.set_title(title); tidy(ax)

    sweep(axs[0], 'kick', 'strict_recovery_s', 'kick size (°/s)', 'Strict recovery (2° band)', 'time (s)')
    sweep(axs[1], 'sustained', 'recovery_s', 'push size (× τ_ref, 0.5 s)', 'Recovery after the push', 'time (s)')
    sweep(axs[2], 'sustained', 'max_tilt_during', 'push size (× τ_ref, 0.5 s)', 'Peak tilt during the push', 'tilt (°)')
    axs[0].legend(loc='upper left')
    k = t[(t.test == 'kick') & (t.level == 1000.0)]
    g = k.groupby(['ctl', 'theta']).overshoot.mean()
    th = np.radians(sorted(k.theta.unique()))
    for c, col in (('PID', PID), ('DQN', DQN)):
        v = g[c].values
        axp.plot(np.r_[th, th[0]], np.r_[v, v[0]], color=col, lw=1.6, label=c)
        axp.fill(np.r_[th, th[0]], np.r_[v, v[0]], color=col, alpha=0.12)
    axp.set_ylim(0, 6); axp.set_yticks([2, 4, 6]); axp.set_yticklabels(['2°', '4°', '6°'], fontsize=9)
    axp.set_rlabel_position(112)
    axp.set_xticks(np.radians([0, 90, 180, 270])); axp.set_xticklabels(['+roll', '+pitch', '−roll', '−pitch'], fontsize=10)
    axp.grid(color='#DDDDDD', lw=0.6); axp.spines['polar'].set_linewidth(0.6)
    axp.set_title('Overshoot by kick direction, 1000 °/s', loc='center', pad=12)
    for a, l in zip(axs + [axp], 'abcd'):
        letter(fig, a, l, dx=-0.085, dy=0.035)
    save(fig, out('fig_sweep.png'))


# ---------------------------------------------------------------- robustness to model changes
def fig_robust():
    conds = [('nominal', 'nominal'), ('mass12', 'mass\n+20%'), ('delay20', 'motor delay\n20 ms')]
    mets = [('Success rate (%)', 'kick', 'success', None), ('Recovery, kick 1000 °/s (s)', 'kick', 'recovery_s', 1000.0),
            ('Peak tilt, push 0.5 (°)', 'sustained', 'max_tilt_during', 0.5)]
    fig, axs = plt.subplots(1, 3, figsize=(7.3, 3.3))
    for ax, (ttl, test, col, lev) in zip(axs, mets):
        top = 0
        for i, (key, lab) in enumerate(conds):
            t = trials(key)
            if col == 'success':
                g = t.groupby('controller').success.mean() * 100
                p, d = g['PID'], g[[c for c in g.index if c.startswith('DQN')]].values
            else:
                p, d = by_seed(t, test, col, lev)
            seed_bar(ax, i - 0.19, [p], PID, label='PID' if i == 0 else None)
            m = seed_bar(ax, i + 0.19, d, DQN, label='DQN' if i == 0 else None)
            for x, v, hi in ((i - 0.19, p, p), (i + 0.19, m, np.nanmax(d) if np.any(~np.isnan(d)) else np.nan)):
                if np.isnan(v):
                    ax.text(x, 0, 'n/a', ha='center', va='bottom', fontsize=9.5, color=GREY)
                else:
                    ax.text(x, hi, f'{v:.0f}' if col == 'success' else (f'{v:.2f}' if '(s)' in ttl else f'{v:.1f}'),
                            ha='center', va='bottom', fontsize=10)
        ax.set_xticks(range(len(conds))); ax.set_xticklabels([c[1] for c in conds], fontsize=10.5)
        ax.set_title(ttl, fontsize=12); tidy(ax)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', ncol=2, fontsize=11, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=1.0)
    save(fig, out('fig_robust.png'))


# ---------------------------------------------------------------- real flight
def fig_realflight():
    d = pd.read_csv(LOG)
    t = d.t.values
    ts = t[d['mode'].values == 'DQN'][0]
    tf = ts + 4.6
    fig, axs = plt.subplots(3, 1, figsize=(7.3, 5.1), sharex=True, gridspec_kw={'height_ratios': [1.1, 1.1, 0.75]})
    for a in axs:
        a.axvspan(ts, t[-1], color=DQN, alpha=0.08, lw=0)
        a.axvline(ts, color=DQN, lw=1.0, ls='--'); a.axvline(tf, color=INK, lw=1.0, ls=':')
        tidy(a)
    axs[0].plot(t, d.roll.clip(-30, 30), color=ROLL_C, lw=1.0, label='roll')
    axs[0].plot(t, d.pitch.clip(-30, 30), color=PITCH_C, lw=1.0, label='pitch')
    axs[0].set_ylim(-30, 30); axs[0].set_ylabel('angle (°)')
    axs[0].legend(ncol=2, loc='lower left', fontsize=10.5)
    axs[0].text(0.3, 21, 'firmware PID in control', color=PID, fontsize=12, fontweight='bold')
    axs[0].text(ts + 0.15, 21, 'DQN', color=DQN, fontsize=12, fontweight='bold')
    axs[0].text(tf - 0.12, -27, 'flips', fontsize=11, ha='right')
    axs[0].annotate('', xy=(ts, 11), xytext=(tf, 11), arrowprops=dict(arrowstyle='<->', lw=0.9))
    axs[0].text((ts + tf) / 2, 12.5, '4.6 s', ha='center', fontsize=11)
    axs[0].text(2.9, -14, 'hand\nbumps', ha='center', fontsize=10, color=GREY)
    axs[1].plot(t, d.roll_rate.clip(-400, 400), color=ROLL_C, lw=0.8)
    axs[1].plot(t, d.pitch_rate.clip(-400, 400), color=PITCH_C, lw=0.8)
    axs[1].set_ylim(-400, 400); axs[1].set_ylabel('rate (°/s)')
    m = d['mode'].values == 'DQN'
    axs[2].step(t[m], d.cmd_roll[m], where='post', color=DQN, lw=0.8)
    axs[2].set_ylabel('DQN roll\ncommand (°/s)'); axs[2].set_ylim(-110, 110); axs[2].set_yticks([-90, 0, 90])
    axs[2].text(ts - 0.2, 0, '23 switches / s', ha='right', va='center', fontsize=11, color=DQN)
    axs[2].set_xlabel('time (s)'); axs[2].set_xlim(0, t[-1])
    fig.align_ylabels(axs)
    fig.tight_layout(h_pad=0.6)
    save(fig, out('fig_realflight.png'))


# ---------------------------------------------------------------- calibration grid
def fig_sysid():
    g = pd.read_csv(os.path.join(SYSID, 'grid.csv'))
    best = json.load(open(os.path.join(SYSID, 'best.json')))
    real = best['real_pid']
    g = g[g.pid_tumbled == 0].copy().sort_values('score')
    top = g.head(20)
    fig = plt.figure(figsize=(7.3, 5.2))
    ax = fig.add_axes([0.11, 0.57, 0.55, 0.36])
    ax.scatter(g.rate_rms, g.tilt_rms, c=g.thrust_limit, cmap='Greys_r', vmin=0.4, vmax=1.15, s=9, lw=0, zorder=2)
    ax.scatter(top.rate_rms, top.tilt_rms, s=30, facecolor='none', edgecolor='#548235', lw=1.1, zorder=3, label='20 closest sims')
    ax.scatter([real['rate_rms']], [real['tilt_rms']], marker='*', s=260, color=DQN, edgecolor='white', lw=0.6, zorder=4,
               label='real drone')
    ax.set_xlabel('gyro-rate RMS (°/s)'); ax.set_ylabel('tilt RMS (°)')
    ax.set_xlim(0, 85); ax.set_ylim(0, 5)
    ax.legend(loc='upper left', fontsize=10.5); tidy(ax, 'both')
    ax.set_title(f'Each dot = one simulated PID hover ({len(g)})')
    fig.text(0.70, 0.86, 'darker dot\n= weaker battery', fontsize=10.5, color=GREY, va='top')
    params = [('motor_delay_ms', 'motor delay (ms)'), ('motor_tau_ms', 'motor lag (ms)'), ('gyro_noise_dps', 'gyro noise (°/s)'),
              ('dist_torque', 'turbulence (× τ_ref)'), ('dist_tau_s', 'turbulence speed (s)'), ('thrust_limit', 'battery headroom'),
              ('motor_mismatch', 'motor mismatch')]
    ax2 = fig.add_axes([0.34, 0.04, 0.6, 0.38])
    full = pd.read_csv(os.path.join(SYSID, 'grid.csv'))
    for i, (col, lab) in enumerate(params):
        vals = sorted(full[col].unique())
        frac = top[col].value_counts(normalize=True)
        y = len(params) - 1 - i
        for j, v in enumerate(vals):
            f = frac.get(v, 0.0)
            ax2.add_patch(Rectangle((j - 0.46, y - 0.42), 0.92, 0.84, fc=plt.get_cmap('Greens')(0.06 + 0.85 * f), ec='white', lw=0.8))
            vs = f'{v * 100:.0f}%' if col in ('thrust_limit', 'motor_mismatch') else f'{v:g}'
            ax2.text(j, y, vs, ha='center', va='center', fontsize=11, color='white' if f > 0.55 else INK)
        ax2.text(-0.62, y, lab, ha='right', va='center', fontsize=11.5)
    ax2.set_xlim(-0.5, 2.5); ax2.set_ylim(-0.5, len(params) - 0.5); ax2.axis('off')
    ax2.set_title('Values used by the 20 closest sims (darker = more often)', fontsize=12, loc='right')
    letter(fig, ax, 'a', dx=-0.1, dy=0.02); fig.text(0.03, 0.44, 'b', fontsize=15, fontweight='bold')
    save(fig, out('fig_sysid.png'))


# ---------------------------------------------------------------- calibrated (realistic) simulator
def fig_realistic():
    fig, axs = plt.subplots(2, 1, figsize=(7.3, 5.3))
    h = trials('healthy')
    for i, test in enumerate(['tilt', 'kick', 'sustained']):
        p, d = by_seed(h, test, 'ss_err')
        seed_bar(axs[0], i - 0.19, [p], PID, label='PID' if i == 0 else None)
        m = seed_bar(axs[0], i + 0.19, d, DQN, label='DQN' if i == 0 else None)
        axs[0].text(i - 0.19, p + 0.1, f'{p:.1f}°', ha='center', va='bottom', fontsize=10.5)
        axs[0].text(i + 0.19, np.max(d) + 0.1, f'{m:.1f}°', ha='center', va='bottom', fontsize=10.5)
    axs[0].set_xticks(range(3)); axs[0].set_xticklabels(['initial tilt', 'kicks 100–1000 °/s', 'pushes 0.1–0.5 × τ_ref'])
    axs[0].set_ylabel('mean tilt (°)'); axs[0].set_title('Healthy battery: how level the drone stays (lower = better)')
    axs[0].set_ylim(0, 8); axs[0].legend(loc='upper left'); tidy(axs[0])
    w = trials('weak')
    groups = [('healthy battery\npush 0.5', h, 'sustained', 0.5), ('weak battery\ninitial tilt', w, 'tilt', None),
              ('weak battery\nkicks', w, 'kick', None), ('weak battery\npushes', w, 'sustained', None)]
    for i, (lab, t, test, lev) in enumerate(groups):
        p, d = by_seed(t, test, 'tumbled', lev)
        p, d = p * 100, np.asarray(d) * 100
        seed_bar(axs[1], i - 0.19, [p], PID)
        m = seed_bar(axs[1], i + 0.19, d, DQN)
        axs[1].text(i - 0.19, p + 1, f'{p:.0f}%', ha='center', va='bottom', fontsize=10.5)
        axs[1].text(i + 0.19, np.max(d) + 1, f'{m:.0f}%', ha='center', va='bottom', fontsize=10.5)
    axs[1].axvline(0.5, color='#BBBBBB', lw=0.8, ls='--')
    axs[1].set_xticks(range(4)); axs[1].set_xticklabels([g[0] for g in groups], fontsize=10.5)
    axs[1].set_ylabel('tumble rate (%)'); axs[1].set_title('How often the drone tumbles (lower = better)')
    axs[1].set_ylim(0, 60); tidy(axs[1])
    fig.tight_layout(h_pad=1.6)
    letter(fig, axs[0], 'a', dx=-0.09, dy=0.01); letter(fig, axs[1], 'b', dx=-0.09, dy=0.01)
    save(fig, out('fig_realistic.png'))


# ---------------------------------------------------------------- domain randomization (2 x 2)
def fig_dr():
    a, b = trials('nominal'), trials('dr_nominal')
    wa, wb = trials('weak'), trials('dr_weak')
    mets = [('Leftover tilt (°)', a, b, 'tilt', 'ss_err', None, 1),
            ('Command changes per second', a, b, 'kick', 'switch_per_s', None, 1),
            ('Strict recovery, kick 1000 °/s (s)', a, b, 'kick', 'strict_recovery_s', 1000.0, 1),
            ('Tumbles, weak battery, initial tilt (%)', wa, wb, 'tilt', 'tumbled', None, 100)]
    fig, axs = plt.subplots(2, 2, figsize=(7.3, 5.0))
    for ax, (ttl, t0, t1, test, col, lev, sc) in zip(axs.flat, mets):
        _, d0 = by_seed(t0, test, col, lev)
        _, d1 = by_seed(t1, test, col, lev)
        m0 = seed_bar(ax, 0, np.asarray(d0) * sc, DQN, w=0.55)
        m1 = seed_bar(ax, 1, np.asarray(d1) * sc, '#F4B183', w=0.55)
        for x, m, d in ((0, m0, d0), (1, m1, d1)):
            ax.text(x, np.max(np.asarray(d) * sc) * 1.03, f'{m:.2f}' if m < 3 else f'{m:.1f}', ha='center', va='bottom', fontsize=11)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['final model', 'DR retrain'])
        ax.set_title(ttl, fontsize=12); tidy(ax)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    fig.tight_layout(h_pad=1.8, w_pad=2.0)
    save(fig, out('fig_dr.png'))


# ---------------------------------------------------------------- recovery definition (illustrative)
def fig_recovery_def():
    fig, ax = plt.subplots(figsize=(7.3, 4.4))
    t = np.linspace(-0.1, 1.2, 700)
    tilt = np.where(t < 0, 0, 25 * (t / 0.06) * np.exp(1 - t / 0.06))
    tilt = tilt + np.where(t > 0, 2.6 * np.exp(-((t - 0.45) / 0.11) ** 2) + 0.9 / (1 + np.exp(-(t - 0.6) / 0.05)), 0)
    ax.axhspan(0, 5, color='#70AD47', alpha=0.13, lw=0); ax.axhspan(0, 2, color='#70AD47', alpha=0.16, lw=0)
    ax.plot(t, tilt, color=INK, lw=2)
    ax.axvline(0, color=GREY, ls='--', lw=1)
    tr = float(t[np.argmax((t > 0.1) & (tilt < 5))])
    ax.axvspan(tr, tr + 0.3, color=PID, alpha=0.10, lw=0)
    ax.annotate('', xy=(tr, 3.4), xytext=(0, 3.4), arrowprops=dict(arrowstyle='<->', lw=1.1, color=PID))
    ax.text(tr / 2, 4.2, 'recovery time', color=PID, ha='center', va='bottom', fontsize=12.5, fontweight='bold')
    ax.text(tr + 0.15, 17, 'must stay inside\nfor 0.3 s:\ntilt ≤ 5°\nrate ≤ 30 °/s', color=PID, ha='center', fontsize=11.5, linespacing=1.2)
    ax.text(1.18, 5.4, '5° band', fontsize=11.5, ha='right', color='#548235')
    ax.text(1.18, 2.4, '2° band (strict)', fontsize=11.5, ha='right', color='#548235')
    ax.annotate('peak tilt', xy=(0.06, 25), xytext=(0.18, 23.5), fontsize=12, arrowprops=dict(arrowstyle='-', lw=0.8))
    ax.annotate('overshoot / wobble', xy=(0.45, 3.3), xytext=(0.62, 9.5), fontsize=12, arrowprops=dict(arrowstyle='-', lw=0.8))
    ax.annotate('leftover tilt\n(mean of last 0.5 s)', xy=(1.0, 1.0), xytext=(0.95, 13), fontsize=12, ha='center',
                arrowprops=dict(arrowstyle='-', lw=0.8))
    ax.text(0.012, 26.5, 'disturbance at t = 0', fontsize=11.5, color=GREY)
    ax.set_xlim(-0.1, 1.2); ax.set_ylim(0, 28)
    ax.set_xlabel('time after the disturbance (s)'); ax.set_ylabel('tilt (°)')
    save(fig, out('fig_recovery_def.png'))


# ---------------------------------------------------------------- example trajectories (optional)
def fig_traces():
    if not glob.glob(os.path.join(R, 'traces', '*.csv')):
        print('no traces\\*.csv yet: run export_traces.py first (needs the simulator) - skipped')
        return
    cases = [('kick1000', 'Kick 1000 °/s'), ('sustained05', 'Push 0.5 × τ_ref for 0.5 s')]
    fig, axs = plt.subplots(2, 1, figsize=(7.3, 5.0))
    for ax, (key, ttl) in zip(axs, cases):
        p = os.path.join(R, 'traces', key + '.csv')
        if not os.path.exists(p):
            ax.axis('off'); continue
        d = pd.read_csv(p)
        ax.axhspan(0, 5, color='#70AD47', alpha=0.12, lw=0)
        if key.startswith('sustained'):
            ax.axvspan(0, 0.5, color=YELLOW, alpha=0.15, lw=0)
        for c, col in (('PID', PID), ('DQN', DQN)):
            ax.plot(d.t, d[c], color=col, lw=1.8, label=c)
        ax.axvline(0, color=GREY, lw=0.8, ls='--')
        ax.set_title(ttl); ax.set_ylabel('tilt (°)'); tidy(ax)
    axs[1].set_xlabel('time after the disturbance (s)'); axs[0].legend(loc='upper right')
    fig.tight_layout()
    save(fig, out('fig_traces.png'))


# ---------------------------------------------------------------- small signal pictures used inside the PPT diagrams
def assets():
    d = pd.read_csv(LOG)
    def mini(fn, xs, ys_list, cols, size=(2.2, 0.75), lw=1.1, ylim=None, fill=None):
        fig = plt.figure(figsize=size); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
        for y, c in zip(ys_list, cols):
            ax.plot(xs, y, color=c, lw=lw)
        if fill is not None:
            ax.axvspan(*fill, color=DQN, alpha=0.12, lw=0)
        if ylim: ax.set_ylim(*ylim)
        ax.set_xlim(xs[0], xs[-1])
        fig.savefig(os.path.join(AS, fn), transparent=True, dpi=300, bbox_inches=None, pad_inches=0); plt.close(fig)
    seg = d[(d.t > 4.2) & (d.t < 6.6)]
    mini('imu_angle.png', seg.t.values, [seg.roll.values, seg.pitch.values], [ROLL_C, PITCH_C], ylim=(-4, 4))
    mini('imu_rate.png', seg.t.values, [seg.roll_rate.values, seg.pitch_rate.values], [ROLL_C, PITCH_C], ylim=(-50, 50))
    pid = d[(d.t > 7.5) & (d.t < 11.5)]
    mini('log_pid.png', pid.t.values, [pid.roll_rate.values, pid.pitch_rate.values], [ROLL_C, PITCH_C], ylim=(-160, 160))
    full = d[d.t < 16.45]
    mini('log_full.png', full.t.values, [full.roll.clip(-12, 12).values, full.pitch.clip(-12, 12).values], [ROLL_C, PITCH_C],
         size=(2.6, 0.8), ylim=(-13, 13), lw=0.9, fill=(11.82, 16.45))
    # RMS picture: signal with +-RMS band
    x = pid.t.values; y = pid.roll_rate.values; r = np.sqrt(np.mean(y ** 2))
    fig = plt.figure(figsize=(1.6, 0.7)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.axhspan(-r, r, color=PID, alpha=0.15, lw=0); ax.plot(x, y, color=ROLL_C, lw=0.9); ax.set_ylim(-160, 160); ax.set_xlim(x[0], x[-1])
    fig.savefig(os.path.join(AS, 'feat_rms.png'), transparent=True, dpi=300); plt.close(fig)
    yt = pid.roll.values; rt = np.sqrt(np.mean(yt ** 2))
    fig = plt.figure(figsize=(1.6, 0.7)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.axhspan(-rt, rt, color='#70AD47', alpha=0.2, lw=0); ax.plot(x, yt, color=PITCH_C, lw=0.9); ax.set_ylim(-8, 8); ax.set_xlim(x[0], x[-1])
    fig.savefig(os.path.join(AS, 'feat_tilt.png'), transparent=True, dpi=300); plt.close(fig)
    # spectrum with peak marker
    yy = d[(d['mode'] == 'PID') & (d.t > 2)].roll_rate.values
    f = np.fft.rfftfreq(len(yy), 0.01); P = np.abs(np.fft.rfft(yy - yy.mean())) ** 2
    k = np.ones(5) / 5; P = np.convolve(P, k, 'same')
    sel = (f > 0.3) & (f < 20)
    fig = plt.figure(figsize=(1.6, 0.7)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.semilogy(f[sel], P[sel], color='#7F6000', lw=0.9)
    fp = f[sel][np.argmax(P[sel])]; ax.axvline(fp, color=DQN, lw=1.0, ls='--')
    fig.savefig(os.path.join(AS, 'feat_freq.png'), transparent=True, dpi=300); plt.close(fig)
    # match scatter mini
    g = pd.read_csv(os.path.join(SYSID, 'grid.csv')); g = g[g.pid_tumbled == 0]
    real = json.load(open(os.path.join(SYSID, 'best.json')))['real_pid']
    fig = plt.figure(figsize=(1.5, 1.2)); ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.scatter(g.rate_rms, g.tilt_rms, s=2, color='#A6A6A6', lw=0)
    tp = g.sort_values('score').head(20)
    ax.scatter(tp.rate_rms, tp.tilt_rms, s=7, facecolor='none', edgecolor='#548235', lw=0.6)
    ax.scatter([real['rate_rms']], [real['tilt_rms']], marker='*', s=70, color=DQN, edgecolor='white', lw=0.4)
    ax.set_xlim(0, 85); ax.set_ylim(0, 5); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_linewidth(0.6)
    fig.savefig(os.path.join(AS, 'match.png'), transparent=True, dpi=300); plt.close(fig)
    # epsilon schedule
    xs = np.linspace(0, 1, 200); eps = np.where(xs < 0.3, 1 - 0.95 * xs / 0.3, 0.05)
    fig = plt.figure(figsize=(1.6, 0.7)); ax = fig.add_axes([0.02, 0.05, 0.96, 0.9])
    ax.plot(xs, eps, color=DQN, lw=1.4); ax.set_ylim(0, 1.05); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_linewidth(0.6)
    fig.savefig(os.path.join(AS, 'epsilon.png'), transparent=True, dpi=300); plt.close(fig)
    # disturbance profiles + illustrative tilt curves
    tt = np.linspace(0, 1, 300)
    def prof(fn, y, c, lw=1.6, lim=(-0.15, 1.2)):
        fig = plt.figure(figsize=(1.3, 0.55)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
        ax.plot(tt, y, color=c, lw=lw); ax.set_ylim(*lim); ax.set_xlim(0, 1)
        fig.savefig(os.path.join(AS, fn), transparent=True, dpi=300); plt.close(fig)
    prof('dist_tilt.png', np.where(tt < 0.15, np.nan, np.exp(-6 * (tt - 0.15)) * np.cos(9 * (tt - 0.15))), INK, lim=(-0.5, 1.1))
    prof('dist_kick.png', np.where((tt > 0.3) & (tt < 0.34), 1.0, 0.0), DQN)
    prof('dist_push.png', np.where((tt > 0.3) & (tt < 0.7), 1.0, 0.0), '#BF9000')
    # upside-down / flip trace from the real flight (validation picture)
    fl = d[(d.t > 14.5) & (d.t < 16.9)]
    mini('flip.png', fl.t.values, [fl.roll.clip(-60, 60).values], [DQN], size=(1.6, 0.7), ylim=(-62, 62))
    print('assets ->', AS)


if __name__ == '__main__':
    fig_training(); fig_headline(); fig_sweep(); fig_robust(); fig_realflight()
    fig_sysid(); fig_realistic(); fig_dr(); fig_recovery_def(); fig_traces(); assets()
