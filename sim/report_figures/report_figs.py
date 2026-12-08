"""Draw the figures of the final report from saved results (no simulation).

Run from this folder with the .venv-sim python:  python report_figs.py
Inputs: ../results/ (evaluation results, models, flight log) and data/ (made by export_example_traces.py and export_extra_data.py).
Output: out/fig01_overview.png ... out/fig11_retrain.png, numbered as in the report.
"""
import json, os, glob
import numpy as np, pandas as pd
import matplotlib, matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, '..', 'results') + os.sep
X = os.path.join(HERE, 'data') + os.sep
OUT = os.path.join(HERE, 'out') + os.sep
os.makedirs(OUT, exist_ok=True)
PID, DQN, GREY, INK, LIGHT = '#2F5597', '#C55A11', '#7F7F7F', '#222222', '#E6E6E6'
GREEN = '#70AD47'
FINAL = ['dqn_25a_sw0.05_prop_s0_20261107_142302', 'dqn_25a_sw0.05_prop_s1_20261107_174517', 'dqn_25a_sw0.05_prop_s2_20261107_174607']
EV = dict(nominal='eval_v2_20261118_1524', delay20='eval_v2_20261118_1532', mass12='eval_v2_20261118_1538',
          dr_nominal='eval_v2_20261118_1758', weak='eval_v2_20261118_1804', dr_weak='eval_v2_20261118_1808', healthy='eval_v2_20261118_1819')
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2, 'ytick.major.size': 2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'lines.linewidth': 1.0})



def tidy(ax, grid='y'):
    ax.grid(axis=grid, color='#E8E8E8', lw=0.5, zorder=0); ax.set_axisbelow(True)


def letter(ax, l, x=-0.16, y=1.04):
    ax.text(x, y, l, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


def trials(key):
    t = pd.read_csv(os.path.join(R, EV[key], 'trials.csv'))
    t['ctl'] = np.where(t.controller == 'PID', 'PID', 'DQN'); return t


def per_seed(t, test, col, level=None):
    s = t[t.test == test]
    if level is not None: s = s[np.isclose(s.level, level)]
    g = s.groupby('controller')[col].mean()
    return g['PID'], g[[c for c in g.index if c.startswith('DQN')]].values


def save(fig, name):
    fig.savefig(OUT + name); plt.close(fig); print('saved', name)


def fig_metrics():
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    t = np.linspace(-0.1, 1.2, 700)
    tilt = np.where(t < 0, 0, 25 * (t / 0.06) * np.exp(1 - t / 0.06))
    tilt = tilt + np.where(t > 0, 2.6 * np.exp(-((t - 0.45) / 0.11) ** 2) + 0.9 / (1 + np.exp(-(t - 0.6) / 0.05)), 0)
    ax.axhspan(0, 5, color=GREEN, alpha=0.13, lw=0); ax.axhspan(0, 2, color=GREEN, alpha=0.18, lw=0)
    ax.plot(t, tilt, color=INK, lw=1.2)
    ax.axvline(0, color=GREY, ls='--', lw=0.7)
    tr = float(t[np.argmax((t > 0.1) & (tilt < 5))])
    ax.axvspan(tr, tr + 0.3, color=PID, alpha=0.10, lw=0)
    ax.annotate('', xy=(tr, 3.6), xytext=(0.02, 3.6), arrowprops=dict(arrowstyle='<->', lw=0.7, color=PID))
    ax.text(tr / 2 + 0.015, 0.7, 'recovery time', color=PID, ha='center', va='bottom', fontsize=6, fontweight='bold')
    ax.text(tr + 0.15, 17.5, 'stay inside\nfor 0.3 s:\ntilt ≤ 5°\nrate ≤ 30 °/s', color=PID, ha='center', fontsize=6.3, linespacing=1.1)
    ax.text(1.19, 5.5, '5° band', fontsize=6.3, ha='right', color='#548235')
    ax.text(1.19, 2.45, '2° band (strict)', fontsize=6.3, ha='right', color='#548235')
    ax.annotate('peak tilt', xy=(0.06, 25), xytext=(0.17, 23.5), fontsize=6.5, arrowprops=dict(arrowstyle='-', lw=0.5))
    ax.annotate('swing past level\n(overshoot)', xy=(0.45, 3.3), xytext=(0.66, 9.5), fontsize=6.5, ha='center',
                arrowprops=dict(arrowstyle='-', lw=0.5))
    ax.annotate('leftover tilt\n(mean of last 0.5 s)', xy=(1.0, 1.0), xytext=(1.0, 14.5), fontsize=6.5, ha='center',
                arrowprops=dict(arrowstyle='-', lw=0.5))
    ax.text(0.015, 26.3, 'disturbance', fontsize=6.3, color=GREY)
    ax.set_xlim(-0.1, 1.2); ax.set_ylim(0, 28.5)
    ax.set_xlabel('time after the disturbance (s)'); ax.set_ylabel('tilt (°)')
    save(fig, 'fig_metrics.png')


def fig_training():
    ret = json.load(open(X + 'returns20.json'))
    fig, ax = plt.subplots(figsize=(3.45, 1.55))
    C = []
    for f in FINAL:
        d = np.load(R + f + '/evaluations.npz'); C.append(d['results'].mean(1)); ts = d['timesteps'] / 1e3
    C = np.array(C)
    ax.fill_between(ts, C.min(0), C.max(0), color=DQN, alpha=0.2, lw=0)
    ax.plot(ts, C.mean(0), color=DQN, lw=1.2, label='DQN (mean of 3 seeds, band: min–max)')
    ax.axhline(np.mean(ret['PID']), color=PID, lw=0.9, ls='--', label=f'firmware PID ({np.mean(ret["PID"]):.1f})')
    ax.axhline(np.mean(ret['ZERO']), color=GREY, lw=0.9, ls=':', label=f'zero rotation rate ({np.mean(ret["ZERO"]):.0f})')
    ax.set_xlim(0, 500); ax.set_ylim(min(-42, C.min() * 1.05), 2)
    ax.set_xlabel('training steps (×1000)'); ax.set_ylabel('score per episode')
    ax.legend(loc='lower right', fontsize=6.5); tidy(ax)
    save(fig, 'fig2_training.png')


def fig_examples():
    fig, axs = plt.subplots(2, 1, figsize=(3.45, 2.9), gridspec_kw=dict(hspace=0.75))
    for ax, key, ttl, xmax in ((axs[0], 'kick', 'Kick of 1000 °/s', 1.2), (axs[1], 'push', 'Push of 0.5 τ$_{\\mathrm{ref}}$ for 0.5 s', 1.6)):
        if key == 'push': ax.axvspan(0, 0.5, color='#FBE5D6', lw=0, zorder=0)
        ax.axhspan(-5, 5, color=GREEN, alpha=0.12, lw=0); ax.axhline(0, color=GREY, lw=0.5)
        for ctl, c, lab in (('PID', PID, 'firmware PID'), ('DQN', DQN, 'DQN (seed 1)')):
            d = pd.read_csv(X + f'{key}_{ctl}.csv'); d = d[d.t >= 0.9]
            ax.plot(d.t - 1.0, d.roll, color=c, lw=1.0, label=lab)
        ax.axvline(0, color=GREY, lw=0.6, ls='--')
        ax.set_xlim(-0.1, xmax); ax.set_ylabel('roll angle (°)'); ax.set_title(ttl); tidy(ax)
        ax.set_xlabel('time after the disturbance starts (s)')
    axs[0].set_ylim(-9, 29); axs[1].set_ylim(-9, 13)
    axs[1].text(0.25, 11.0, 'push on', ha='center', fontsize=6.3, color='#C55A11')
    axs[0].legend(loc='upper right', ncol=1, fontsize=6.5)
    save(fig, 'fig_examples.png')


def fig_ratio():
    t = trials('nominal')
    rows = [('Strict recovery, kick 1000 °/s', 'kick', 'strict_recovery_s', 1000.0, 's'),
            ('Overshoot, kick 1000 °/s', 'kick', 'overshoot', 1000.0, '°'),
            ('Recovery, push 0.5 τ$_{\\mathrm{ref}}$', 'sustained', 'recovery_s', 0.5, 's'),
            ('Peak tilt, push 0.5 τ$_{\\mathrm{ref}}$', 'sustained', 'max_tilt_during', 0.5, '°'),
            ('Overshoot, initial tilt', 'tilt', 'overshoot', None, '°'),
            ('Recovery, kick 250 °/s', 'kick', 'recovery_s', 250.0, 's'),
            ('Leftover tilt, initial tilt', 'tilt', 'ss_err', None, '°')]
    fig, ax = plt.subplots(figsize=(3.45, 2.45))
    vals = []
    for i, (lab, test, col, lev, unit) in enumerate(rows):
        p, d = per_seed(t, test, col, lev); dm = float(np.mean(d)); r = np.log2(dm / p)
        vals.append((lab, p, dm, r, unit))
    lo = np.floor(min(v[3] for v in vals)) - 0.2; hi = max(v[3] for v in vals) + 2.0
    for i, (lab, p, dm, r, unit) in enumerate(vals):
        y = len(vals) - 1 - i
        ax.barh(y, r, 0.6, color=DQN if r < 0 else PID, zorder=2)
        f = (lambda v: f'{v:.2f}') if unit == 's' else (lambda v: f'{v:.1f}')
        ax.text(max(r, 0) + 0.12, y, f'{f(p)} → {f(dm)} {unit}', va='center', ha='left', fontsize=7, color=INK)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels([v[0] for v in vals][::-1], fontsize=7.5)
    ticks = np.arange(lo // 1 + 1, max(v[3] for v in vals) // 1 + 2)
    ax.set_xticks(ticks); ax.set_xticklabels([f'{2 ** k:g}×' if k >= 0 else f'1/{2 ** -k:g}×' for k in ticks], fontsize=7)
    ax.set_xlim(lo, hi); ax.set_ylim(-0.6, len(vals) - 0.1)
    ax.set_xlabel('DQN ÷ PID (log scale; left of 1× = DQN better)', fontsize=7)
    ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); tidy(ax, 'x')
    print('ratio values', [(v[0][:18], round(v[1], 3), round(v[2], 3), round(2 ** v[3], 2)) for v in vals])
    save(fig, 'fig_ratio.png')


def fig_sweep():
    t = trials('nominal')
    spec = [('kick', [100, 250, 500, 750, 1000], 'kick size (°/s)',
             [('recovery_s', 'Back within 5°', 'time (s)'), ('strict_recovery_s', 'Settled within 2°', 'time (s)'), ('overshoot', 'Overshoot past level', 'angle (°)')]),
            ('sustained', [0.1, 0.2, 0.3, 0.4, 0.5], 'push size (× τ$_{ref}$, 0.5 s)',
             [('recovery_s', 'Back within 5° after the push', 'time (s)'), ('strict_recovery_s', 'Settled within 2°', 'time (s)'), ('max_tilt_during', 'Peak tilt during the push', 'angle (°)')])]
    fig, axs = plt.subplots(2, 3, figsize=(7.1, 2.95))
    for r, (test, lv, xl, cols) in enumerate(spec):
        for c, (col, title, yl) in enumerate(cols):
            ax = axs[r, c]
            P, Dm, Dlo, Dhi = [], [], [], []
            for l in lv:
                p, d = per_seed(t, test, col, l); P.append(p); Dm.append(d.mean()); Dlo.append(d.min()); Dhi.append(d.max())
            ax.fill_between(lv, Dlo, Dhi, color=DQN, alpha=0.2, lw=0)
            ax.plot(lv, P, 'o-', color=PID, ms=2.5, label='PID')
            ax.plot(lv, Dm, 'o-', color=DQN, ms=2.5, label='DQN')
            ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_xticks(lv); tidy(ax)
            letter(ax, 'abcdef'[r * 3 + c], x=-0.27)
            if r == 0 and c == 0: ax.legend(loc='upper left')
    axs[0, 0].text(-0.45, 0.5, 'Kicks', transform=axs[0, 0].transAxes, rotation=90, va='center', fontsize=9, fontweight='bold')
    axs[1, 0].text(-0.45, 0.5, 'Pushes', transform=axs[1, 0].transAxes, rotation=90, va='center', fontsize=9, fontweight='bold')
    fig.tight_layout(w_pad=1.6, h_pad=1.2)
    save(fig, 'fig3_sweep.png')


def first_hold(t, ok, hold=0.3, hz=50):
    H = int(round(hold * hz))
    for i in range(len(ok) - H + 1):
        if ok[i:i + H].all(): return t[i]
    return np.nan


def fig_rule():
    d = pd.read_csv(X + 'kick_DQN.csv'); d = d[d.t >= 1.0].reset_index(drop=True)
    tt = d.t.values - 1.0
    tilt = np.maximum(d.roll.abs(), d.pitch.abs()).values
    rate = np.maximum(d.p.abs(), d.q.abs()).values
    t_tilt = first_hold(tt, tilt <= 5)
    t_both = first_hold(tt, (tilt <= 5) & (rate <= 30))
    to = pd.read_csv(R + 'eval_v2_tiltonly/summary.csv'); tb = pd.read_csv(R + EV['nominal'] + '/summary.csv')
    fig = plt.figure(figsize=(3.45, 3.3))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1.1, 1.15], hspace=0.95)
    a1 = fig.add_subplot(gs[0]); a2 = fig.add_subplot(gs[1], sharex=a1); a3 = fig.add_subplot(gs[2])
    a1.axhspan(0, 5, color=LIGHT, lw=0); a1.plot(tt, tilt, color=DQN); a1.set_ylim(0, 27); a1.set_ylabel('tilt (°)')
    a2.axhspan(0, 30, color=LIGHT, lw=0); a2.plot(tt, rate, color=DQN)
    a2.set_yscale('symlog', linthresh=30, linscale=1.0); a2.set_ylim(0, 1000)
    a2.set_yticks([0, 30, 100, 300, 1000]); a2.set_yticklabels(['0', '30', '100', '300', '1000'])
    a2.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a2.set_ylabel('rotation\nrate (°/s)')
    a2.set_xlabel('time after a 1000 °/s kick (s)'); a1.set_xlim(0, 1.0)
    for ax in (a1, a2):
        ax.axvline(t_tilt, color=INK, lw=0.8, ls='--'); ax.axvline(t_both, color=INK, lw=0.8)
    a1.text(t_tilt + 0.01, 20, 'tilt-only rule', fontsize=6.5); a1.text(t_both + 0.01, 12, 'tilt + rate rule', fontsize=6.5)
    a1.set_title('One DQN recovery (seed 1)'); letter(a1, 'a', x=-0.2)
    a2.text(0.6, 0.62, 'band: 30 °/s', transform=a2.transAxes, ha='center', fontsize=6.5, color=GREY)
    a1.text(0.6, 0.45, 'band: 5°', transform=a1.transAxes, ha='center', fontsize=6.5, color=GREY)
    def val(df, ctl):
        r = df[(df.test == 'kick') & (df.level.astype(str) == '1000.0') & (df.controller == ctl)]
        return float(r.recovery_s.iloc[0])
    xs = np.arange(2); w = 0.35
    pv = [val(to, 'PID'), val(tb, 'PID')]; dv = [val(to, 'DQN'), val(tb, 'DQN')]
    b1 = a3.bar(xs - w / 2, pv, w, color=PID, label='PID'); b2 = a3.bar(xs + w / 2, dv, w, color=DQN, label='DQN')
    for b in list(b1) + list(b2):
        a3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f'{b.get_height():.2f}', ha='center', fontsize=6.5)
    a3.set_xticks(xs); a3.set_xticklabels(['tilt only (≤ 5°)', 'tilt ≤ 5° and rate ≤ 30 °/s'])
    a3.set_ylabel('recovery time (s)'); a3.set_ylim(0, 0.85); a3.legend(loc='upper left', ncol=2); tidy(a3)
    a3.set_title('Average over 24 directions, 3 seeds'); letter(a3, 'b', x=-0.2)
    save(fig, 'fig4_rule.png')
    return dict(t_tilt=t_tilt, t_both=t_both, pv=pv, dv=dv)


def fig_realflight():
    log = pd.read_csv(R + 'hw_step4_20261109_031721.csv')
    t = log.t.values; sw = log.t[log['mode'] == 'DQN'].iloc[0]
    fig, axs = plt.subplots(3, 1, figsize=(3.45, 2.9), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 0.8], hspace=0.25))
    axs[0].plot(t, log.roll, color=PID, lw=0.7, label='roll'); axs[0].plot(t, -log.pitch, color=GREEN, lw=0.7, label='pitch')
    axs[0].set_ylim(-40, 40); axs[0].set_ylabel('angle (°)'); axs[0].legend(loc='lower center', ncol=2, bbox_to_anchor=(0.45, 0.0))
    axs[1].plot(t, log.roll_rate, color=PID, lw=0.6); axs[1].plot(t, log.pitch_rate, color=GREEN, lw=0.6)
    axs[1].set_ylim(-500, 500); axs[1].set_ylabel('rotation\nrate (°/s)')
    m = log['mode'] == 'DQN'
    axs[2].step(t[m], log.cmd_roll[m], where='post', color=DQN, lw=0.7); axs[2].set_ylim(-110, 110); axs[2].set_yticks([-90, 0, 90])
    axs[2].set_ylabel('DQN roll\ncmd (°/s)'); axs[2].set_xlabel('time (s)')
    flip = 16.4
    for ax in axs:
        ax.axvspan(sw, flip, color='#FBE5D6', lw=0, zorder=0); ax.axvline(sw, color=DQN, lw=0.8, ls='--'); tidy(ax)
    axs[0].text(9.2, 29, 'firmware PID', color=PID, fontsize=7, fontweight='bold', ha='center'); axs[0].text(sw + 0.2, 29, 'DQN', color=DQN, fontsize=7, fontweight='bold')
    axs[0].annotate('', xy=(flip, 20), xytext=(sw, 20), arrowprops=dict(arrowstyle='<->', lw=0.6))
    axs[0].text((sw + flip) / 2, 22, '4.6 s', ha='center', fontsize=6.5)
    for ax in axs: ax.axvline(flip, color=INK, lw=0.8)
    axs[2].text(flip - 0.1, -100, 'flip', ha='right', fontsize=6.5)
    axs[0].set_xlim(0, flip)
    save(fig, 'fig5_realflight.png')


def fig_tuning():
    g = pd.read_csv(R + 'sysid_20261118_1607/grid.csv'); b = json.load(open(R + 'sysid_20261118_1607/best.json'))
    val = json.load(open(X + 'validation.json')); real = b['real_pid']
    fig = plt.figure(figsize=(7.1, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.85, 1.2], wspace=0.42)
    a = fig.add_subplot(gs[0])
    shade = {1.0: '#D0D0D0', 0.8: '#8C8C8C', 0.7: '#3A3A3A'}
    for lim in (1.0, 0.8, 0.7):
        s = g[g.thrust_limit == lim]
        a.scatter(s.rate_rms, s.tilt_rms, s=3, color=shade[lim], lw=0, label=f'{int(lim * 100)}% motor power')
    top = g.sort_values('score').head(5)
    a.scatter(top.rate_rms, top.tilt_rms, s=22, facecolor='none', edgecolor=GREEN, lw=1.0, label='5 closest')
    for i, (_, r) in enumerate(top.iterrows()):
        a.text(r.rate_rms + 1.2, r.tilt_rms + 0.08, str(i + 1), fontsize=6, color=GREEN)
    a.scatter([real['rate_rms']], [real['tilt_rms']], marker='*', s=34, color=DQN, zorder=5, label='real drone')
    a.set_xlim(0, 95); a.set_ylim(0, 6); a.set_xlabel('shaking: rotation-rate RMS (°/s)'); a.set_ylabel('tilt RMS (°)')
    a.set_title('972 simulated PID hovers'); leg = a.legend(loc='upper left', fontsize=6, handletextpad=0.2); tidy(a)
    for h_, sz in zip(leg.legend_handles, [10, 10, 10, 22, 34]): h_.set_sizes([sz])
    letter(a, 'a', x=-0.2)
    # b: validation flips
    bb = fig.add_subplot(gs[1])
    flips = [sum(v['flipped'] for v in val if v['sim'] == i) for i in range(5)]
    labs = [f"{i + 1}\n±{int(round(r.motor_mismatch * 100))}%" for i, (_, r) in enumerate(top.iterrows())]
    bars = bb.bar(range(5), flips, color=[DQN if f else '#BFBFBF' for f in flips], width=0.6)
    for i, f in enumerate(flips): bb.text(i, f + 0.08, f'{f}/5', ha='center', fontsize=6.5)
    bb.set_xticks(range(5)); bb.set_xticklabels(labs, fontsize=6); bb.set_ylim(0, 5); bb.set_yticks([0, 1, 2, 3, 4, 5])
    bb.set_xlabel('closest simulator, motor difference'); bb.set_ylabel('DQN flips (of 5 runs)')
    bb.set_title('Original DQN, 20 s flights'); tidy(bb); letter(bb, 'b', x=-0.3)
    # c: real DQN flight vs the two tuned-sim runs that stayed up (seeds 0 and 4 of simulator 2)
    c = fig.add_subplot(gs[2])
    log = pd.read_csv(R + 'hw_step4_20261109_031721.csv'); seg = log[(log.t >= 11.82) & (log.t <= 16.4)]
    def rms(p, q):
        p, q = np.asarray(p) - np.mean(p), np.asarray(q) - np.mean(q); return float(np.sqrt((np.mean(p ** 2) + np.mean(q ** 2)) / 2))
    real_rms = rms(seg.roll_rate, seg.pitch_rate)
    real_sw = float(((seg.cmd_roll.diff() != 0) | (seg.cmd_pitch.diff() != 0)).iloc[1:].sum() / (len(seg) / 50))
    sims = []
    for sd in (0, 4):
        d = pd.read_csv(X + f'val_sim1_seed{sd}.csv'); s_ = d[d.t > 1.0]
        sims.append((rms(s_.p, s_.q), float(((d.cmd_r.diff() != 0) | (d.cmd_p.diff() != 0)).iloc[1:].sum() / (len(d) / 50))))
    sims = np.array(sims)
    xs = np.arange(2); w = 0.35
    rv = [real_rms, real_sw]; sv = sims.mean(0)
    c.bar(xs - w / 2, rv, w, color=INK, label='real drone')
    c.bar(xs + w / 2, sv, w, color=DQN, label='tuned sim (2 runs that stayed up)')
    c.errorbar(xs + w / 2, sv, yerr=[sv - sims.min(0), sims.max(0) - sv], color=INK, lw=0.7, capsize=2, ls='none')
    for x_, v in zip(xs - w / 2, rv): c.text(x_, v + 1, f'{v:.0f}', ha='center', fontsize=6.5)
    for x_, v in zip(xs + w / 2, sv): c.text(x_, v + 1.5, f'{v:.0f}', ha='center', fontsize=6.5)
    c.set_xticks(xs); c.set_xticklabels(['shaking:\nrotation-rate RMS (°/s)', 'command changes\nper second'])
    c.set_ylim(0, 75); c.set_title('DQN on the real drone vs simulator 2'); c.legend(loc='upper right', fontsize=6); tidy(c)
    letter(c, 'c', x=-0.2)
    print('fig6c', real_rms, real_sw, sims.tolist())
    save(fig, 'fig6_tuning.png')
    return dict(flips=flips, top=top[['motor_delay_ms', 'motor_tau_ms', 'gyro_noise_dps', 'dist_torque', 'dist_tau_s', 'thrust_limit', 'motor_mismatch', 'rate_rms', 'tilt_rms', 'freq']].to_dict('records'))


def fig_realistic():
    h, w = trials('healthy'), trials('weak')
    fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.5), gridspec_kw=dict(hspace=0.55))
    a = axs[0]; groups = [('initial tilt', 'tilt'), ('kicks', 'kick'), ('pushes', 'sustained')]
    for i, (lab, test) in enumerate(groups):
        p, d = per_seed(h, test, 'ss_err')
        a.bar(i - 0.18, p, 0.34, color=PID); a.bar(i + 0.18, d.mean(), 0.34, color=DQN)
        a.errorbar(i + 0.18, d.mean(), yerr=[[d.mean() - d.min()], [d.max() - d.mean()]], color=INK, lw=0.7, capsize=2)
        a.text(i - 0.18, p + 0.15, f'{p:.1f}', ha='center', fontsize=6.5); a.text(i + 0.18, d.max() + 0.15, f'{d.mean():.1f}', ha='center', fontsize=6.5)
    a.set_xticks(range(3)); a.set_xticklabels([g[0] for g in groups]); a.set_ylabel('average tilt (°)')
    a.set_title('Healthy battery: average tilt'); tidy(a); letter(a, 'a', x=-0.13)
    a.legend(handles=[Line2D([], [], color=PID, lw=5, label='PID'), Line2D([], [], color=DQN, lw=5, label='DQN')], loc='upper left')
    b = axs[1]
    grp = [('healthy\npush 0.5', h, 'sustained', 0.5), ('weak\ninitial tilt', w, 'tilt', None), ('weak\nkicks', w, 'kick', None), ('weak\npushes', w, 'sustained', None)]
    for i, (lab, t, test, lv) in enumerate(grp):
        p, d = per_seed(t, test, 'tumbled', lv); p, d = p * 100, d * 100
        b.bar(i - 0.18, p, 0.34, color=PID); b.bar(i + 0.18, d.mean(), 0.34, color=DQN)
        b.errorbar(i + 0.18, d.mean(), yerr=[[d.mean() - d.min()], [d.max() - d.mean()]], color=INK, lw=0.7, capsize=2)
        b.text(i - 0.18, p + 1, f'{p:.1f}', ha='center', fontsize=6.5); b.text(i + 0.18, d.max() + 1, f'{d.mean():.1f}', ha='center', fontsize=6.5)
    b.axvline(0.5, color=GREY, lw=0.6, ls='--')
    b.set_xticks(range(4)); b.set_xticklabels([g[0] for g in grp]); b.set_ylabel('tumble rate (%)'); b.set_ylim(0, 55)
    b.set_title('How often the drone tumbles'); tidy(b); letter(b, 'b', x=-0.1)
    save(fig, 'fig7_realistic.png')


def fig_retrain():
    r0 = pd.read_csv(R + 'robustness_20261108_0329/robustness_results.csv'); r1 = pd.read_csv(R + 'robustness_20261118_1453/robustness_results.csv')
    def rob(df, cond, col):
        s = df[(df.condition == cond) & (df.test == 'tilt') & (df.controller != 'PID')]
        return s.groupby('controller')[col].mean().values
    n0, d1 = trials('nominal'), trials('dr_nominal'); w0, w1 = trials('weak'), trials('dr_weak')
    items = [('Retrain 1', 'leftover\ntilt (°)', rob(r0, 'mass x1', 'ss_err'), rob(r1, 'mass x1', 'ss_err'), '{:.1f}'),
             ('Retrain 1', 'success at 20 ms\nmotor delay (%)', rob(r0, 'delay 20 ms', 'success') * 100, rob(r1, 'delay 20 ms', 'success') * 100, '{:.0f}'),
             ('Retrain 2', 'leftover\ntilt (°)', per_seed(n0, 'tilt', 'ss_err')[1], per_seed(d1, 'tilt', 'ss_err')[1], '{:.1f}'),
             ('Retrain 2', 'command\nchanges per s', per_seed(n0, 'kick', 'switch_per_s')[1], per_seed(d1, 'kick', 'switch_per_s')[1], '{:.1f}'),
             ('Retrain 2', 'settle within 2°\nafter 1000 °/s (s)', per_seed(n0, 'kick', 'strict_recovery_s', 1000)[1], per_seed(d1, 'kick', 'strict_recovery_s', 1000)[1], '{:.2f}'),
             ('Retrain 2', 'tumbles, weak\nbattery (%)', per_seed(w0, 'tilt', 'tumbled')[1] * 100, per_seed(w1, 'tilt', 'tumbled')[1] * 100, '{:.0f}')]
    fig, axg = plt.subplots(3, 2, figsize=(3.45, 4.3), gridspec_kw=dict(wspace=0.55, hspace=1.05))
    axs = [axg[0, 0], axg[0, 1], axg[1, 0], axg[1, 1], axg[2, 0], axg[2, 1]]
    order = [0, 1, 2, 3, 4, 5]
    out = {}
    for i, (grp, lab, a0, a1, fmt) in enumerate(items):
        ax = axs[i]
        for j, (v, col) in enumerate([(a0, DQN), (a1, '#F4B183')]):
            m = v.mean(); ax.bar(j, m, 0.6, color=col)
            ax.errorbar(j, m, yerr=[[m - v.min()], [v.max() - m]], color=INK, lw=0.7, capsize=2)
            ax.text(j, v.max() * 1.04 + 0.01, fmt.format(m), ha='center', fontsize=6.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['final', grp.lower()], fontsize=6)
        ax.set_title(lab, fontsize=6.8, fontweight='normal', loc='center')
        ax.set_ylim(0, max(a0.max(), a1.max()) * 1.3); tidy(ax)
        out[f'{grp}: {lab}'] = (round(float(a0.mean()), 2), round(float(a1.mean()), 2))
    fig.text(0.0, 0.985, 'Retrain 1: wide ranges (tilt-only test)', fontsize=8, fontweight='bold')
    fig.text(0.0, 0.655, 'Retrain 2: ranges around the tuned values', fontsize=8, fontweight='bold')
    save(fig, 'fig8_retrain.png')
    return out

# report figure number -> (function, file written by it)
ORDER = [(2, fig_metrics, 'fig_metrics.png'), (3, fig_training, 'fig2_training.png'), (4, fig_examples, 'fig_examples.png'),
         (5, fig_ratio, 'fig_ratio.png'), (6, fig_sweep, 'fig3_sweep.png'), (7, fig_rule, 'fig4_rule.png'),
         (8, fig_realflight, 'fig5_realflight.png'), (9, fig_tuning, 'fig6_tuning.png'), (10, fig_realistic, 'fig7_realistic.png'),
         (11, fig_retrain, 'fig8_retrain.png')]

if __name__ == '__main__':
    import shutil
    for num, fn, name in ORDER:
        fn()
        stem = name.split('_', 1)[1] if name.startswith('fig') and name[3].isdigit() else name[4:]
        shutil.move(OUT + name, OUT + f'fig{num:02d}_{stem}')
    print('Fig. 1 is a diagram: Figure1_system_overview.pptx (exported as fig01_overview.png)')
