"""Hand-drawn (matplotlib) schematics: system architecture, evaluation protocol, sim-to-real pipeline."""
import numpy as np
import pandas as pd
from figstyle import *

ROLL_C, PITCH_C = '#3B6FB6', '#2A9D8F'     # roll / pitch traces
CMD_C = '#E69F00'


def trace(ax, x, y, w, h, sig, color, lw=0.7, lo=None, hi=None, z=5):
    sig = np.asarray(sig, float)
    lo = np.nanmin(sig) if lo is None else lo
    hi = np.nanmax(sig) if hi is None else hi
    xs = x + np.linspace(0, w, len(sig))
    ys = y + (np.clip(sig, lo, hi) - lo) / (hi - lo + 1e-9) * h
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle='round')


def framed_trace(ax, x, y, w, h, sigs, colors, title, lo, hi, tags=None):
    ax.add_patch(Rectangle((x, y), w, h, fc='white', ec='#BBBBBB', lw=0.5, zorder=3))
    for s, c in zip(sigs, colors):
        trace(ax, x + 0.8, y + 0.8, w - 1.6, h - 1.6, s, c, lo=lo, hi=hi)
    label(ax, x, y + h + 1.4, title, size=6.5, ha='left', color=GREY)
    if tags:
        for i, (t, c) in enumerate(zip(tags, colors)):
            label(ax, x + w - 0.5 - (len(tags) - 1 - i) * 4.5, y + h + 1.4, t, size=6.5, ha='right', color=c, weight='bold')


# =====================================================================================
def fig_architecture(log_csv, out):
    setup()
    fig = plt.figure(figsize=(7.2, 6.86))
    H = 171.5
    def sub(y0, y1, at=None):
        at = y0 if at is None else at
        a = fig.add_axes([0, at / H, 1, (y1 - y0) / H]); blank(a, (0, 180), (y0, y1)); return a
    axTop = sub(102, 158.5, at=115)      # a, b  (drawn in their own data range)
    axMid = sub(47, 105, at=52)        # c   (overlaps nothing: separate axes)
    ax = axTop

    # ---------------- a: platform and sensing ----------------
    label(ax, 1, 155, 'a', size=11, weight='bold', ha='left', va='top')
    label(ax, 7, 154.6, 'Platform and sensing', size=8, weight='bold', ha='left', va='top')
    box(ax, 1, 103, 87, 46, fc='white', ec='#BBBBBB', lw=0.6, r=1.5, dashed=True, z=1)
    cx, cy = 25, 125
    arm = 11
    for k, (dx, dy, m, spin) in enumerate([(1, 1, 'M1', 'cw'), (1, -1, 'M2', 'ccw'), (-1, -1, 'M3', 'cw'), (-1, 1, 'M4', 'ccw')]):
        ax.plot([cx, cx + dx * arm], [cy, cy + dy * arm], color='#555555', lw=2.2, zorder=3, solid_capstyle='round')
        ax.add_patch(Circle((cx + dx * arm, cy + dy * arm), 5.2, fc='#F4F4F4', ec='#777777', lw=0.7, zorder=4))
        ax.add_patch(Circle((cx + dx * arm, cy + dy * arm), 1.3, fc='#555555', ec='none', zorder=5))
        label(ax, cx + dx * (arm + 7.4), cy + dy * (arm + 4.2), m, size=6.5, color=GREY)
    ax.add_patch(Rectangle((cx - 4, cy - 4), 8, 8, fc='#3A3A3A', ec='none', zorder=5))
    ax.add_patch(Rectangle((cx - 1.6, cy - 1.6), 3.2, 3.2, fc=E_SENSE, ec='none', zorder=6))
    arrow(ax, cx, cy, cx + 0, cy + 19, color=ROLL_C, lw=1.0)      # x forward (up on page)
    arrow(ax, cx, cy, cx - 19, cy, color=PITCH_C, lw=1.0)         # y left
    label(ax, cx + 1.5, cy + 19.5, 'x · roll φ', size=6.5, color=ROLL_C, ha='left', weight='bold')
    label(ax, cx - 19, cy + 2.3, 'y · pitch θ', size=6.5, color=PITCH_C, ha='left', weight='bold')
    label(ax, cx, 106.2, 'Crazyflie 2.1 · 27 g · IMU only', size=6.5, color=GREY)

    d = pd.read_csv(log_csv)
    seg = d[(d.t > 4.2) & (d.t < 6.6)]
    framed_trace(ax, 50, 133, 35, 9, [seg.roll, seg.pitch], [ROLL_C, PITCH_C], 'attitude (deg)', -4, 4, ['φ', 'θ'])
    framed_trace(ax, 50, 118, 35, 9, [seg.roll_rate, seg.pitch_rate], [ROLL_C, PITCH_C], 'body rate (°/s)', -45, 45, ['p', 'q'])
    label(ax, 50, 112.5, 'real flight log · PID hover · 100 Hz', size=6, color=GREY, ha='left', style='italic')
    arrow(ax, 42, 130, 48.5, 136, color='#999999', lw=0.7, ms=5)
    arrow(ax, 42, 122, 48.5, 122, color='#999999', lw=0.7, ms=5)

    # ---------------- b: disturbances ----------------
    label(ax, 92, 155, 'b', size=11, weight='bold', ha='left', va='top')
    label(ax, 98, 154.6, 'Disturbances (identical for PID and DQN)', size=8, weight='bold', ha='left', va='top')
    box(ax, 92, 103, 87, 46, fc='white', ec='#BBBBBB', lw=0.6, r=1.5, dashed=True, z=1)
    t = np.linspace(0, 1, 120)
    cols = [(95, 'Initial tilt', np.r_[np.full(10, np.nan), 24 * np.exp(-6 * t[10:]) * np.cos(9 * t[10:])], 'tilt',
             '50 random starts\n|φ|, |θ| ≤ 30°\n|p|, |q| ≤ 100 °/s'),
            (122.5, 'Kick (impulse)', np.where((t > 0.30) & (t < 0.34), 1.0, 0.0), 'Δω',
             '100 – 1000 °/s\nin one 20 ms step\nafter 1 s hover'),
            (150, 'Sustained push', np.where((t > 0.30) & (t < 0.70), 1.0, 0.0), 'τ',
             '0.1 – 0.5 × τ_ref\nfor 0.5 s\nτ_ref ≈ 7.4 mN·m')]
    for x0, name, sig, ylab, txt in cols:
        label(ax, x0, 145, name, size=7, weight='bold', ha='left')
        ax.add_patch(Rectangle((x0, 129), 25, 12.5, fc='white', ec='#BBBBBB', lw=0.5, zorder=3))
        s = np.nan_to_num(sig, nan=0)
        if name == 'Initial tilt':
            trace(ax, x0 + 1, 130, 23, 10.5, s, GREY, lo=-12, hi=26)
            ax.plot([x0 + 1 + 23 * 10 / 119] * 2, [130, 140.5], color=GREY, lw=0.5, ls=':', zorder=4)
        else:
            trace(ax, x0 + 1, 130, 23, 10.5, s, DQN if name.startswith('Kick') else YELLOW, lw=1.0, lo=-0.1, hi=1.15)
        label(ax, x0 + 0.8, 139.6, ylab, size=6, color=GREY, ha='left', style='italic')
        label(ax, x0 + 24, 128, 't', size=6, color=GREY, ha='right', va='top', style='italic')
        label(ax, x0, 119.5, txt, size=6.3, ha='left', va='center', color=INK, linespacing=1.25)
    # 24 directions
    pcx, pcy = 109, 108.8
    for k in range(24):
        a = np.radians(k * 15)
        ax.plot([pcx, pcx + 4.5 * np.cos(a)], [pcy, pcy + 4.5 * np.sin(a)], color=DQN if k == 0 else '#AAAAAA', lw=0.6, zorder=4)
    label(ax, pcx + 7, pcy + 0.6, '24 directions in the roll–pitch plane (every 15°), 3 DQN seeds', size=6.3, ha='left', color=GREY)

    # ---------------- c: control architecture ----------------
    ax = axMid
    label(ax, 1, 104.5, 'c', size=11, weight='bold', ha='left', va='top')
    label(ax, 7, 104.1, 'Control architecture: the DQN chooses target rates, the firmware flies', size=8, weight='bold', ha='left', va='top')
    box(ax, 1, 49, 178, 49.5, fc='white', ec='#BBBBBB', lw=0.6, r=1.5, dashed=True, z=1)
    y0 = 64                                                    # baseline of the pipeline
    bracket(ax, 17, 116, 94, 'every 20 ms (50 Hz) · learned', E_LEARN)
    bracket(ax, 119, 177, 94, 'every 2 ms (500 Hz) · Crazyflie firmware', E_FW)

    # IMU
    box(ax, 3, y0 + 4, 11, 11, fc=F_SENSE, ec=E_SENSE)
    label(ax, 8.5, y0 + 11.5, 'IMU', size=7, weight='bold')
    label(ax, 8.5, y0 + 7.3, 'gyro +\naccel', size=5.8, color=GREY, linespacing=1.1)
    arrow(ax, 14, y0 + 9.5, 18.5, y0 + 9.5)

    # state tensor (6 cells, vertical)
    st_cols = [F_SENSE, F_SENSE, '#D8EFEC', '#D8EFEC', '#FCEBD0', '#FCEBD0']
    st_txt = ['φ', 'θ', 'p', 'q', 'u_φ', 'u_θ']
    cells(ax, 19, y0 + 20, 6, 6, 3.2, st_cols, st_txt, ec='#9AA9BD', size=6.5, vertical=True)
    label(ax, 22, y0 + 26.3, 'state s', size=7, weight='bold')
    label(ax, 22, y0 - 1.8, '6 (normalised)', size=5.8, color=GREY)
    label(ax, 26.5, y0 + 8.4, 'previous\ncommand', size=5.5, color=GREY, ha='left', linespacing=1.0)

    # Q network: node columns
    layers = [(38, 6, '6'), (49.5, 8, '64'), (61, 8, '64'), (72, 9, '25')]
    pos = []
    for lx, n, lab in layers:
        ys = np.linspace(y0 + 21, y0 + 1, n)
        pos.append((lx, ys))
    for (x1, y1s), (x2, y2s) in zip(pos[:-1], pos[1:]):
        for a in y1s:
            for b in y2s:
                ax.plot([x1, x2], [a, b], color='#E9C9B6', lw=0.25, zorder=2)
    for (lx, ys), (_, n, lab) in zip(pos, layers):
        for k, yy in enumerate(ys):
            hidden = lab == '64' and k == len(ys) // 2
            ax.add_patch(Circle((lx, yy), 1.05, fc='white' if hidden else F_LEARN, ec=E_LEARN, lw=0.6, zorder=4))
        label(ax, lx, y0 - 1.8, lab, size=6, color=GREY)
    label(ax, 55, y0 + 26.3, 'Q-network (MLP, tanh)', size=7, weight='bold')
    arrow(ax, 25.5, y0 + 10.5, 36.3, y0 + 10.5)

    # Q-value grid (5 x 5)
    gx, gy, gc = 85, y0 + 1.5, 3.9
    rng = np.random.default_rng(3)
    lv = np.array([-90, -30, 0, 30, 90])
    q = -0.25 * ((lv[:, None] - 30) / 90) ** 2 - 0.25 * ((lv[None, :] + 30) / 90) ** 2 + rng.normal(0, 0.015, (5, 5))
    qn = (q - q.min()) / (q.max() - q.min())
    cmap = plt.get_cmap('Oranges')
    for i in range(5):
        for j in range(5):
            ax.add_patch(Rectangle((gx + j * gc, gy + (4 - i) * gc), gc, gc, fc=cmap(0.12 + 0.7 * qn[i, j]), ec='white', lw=0.6, zorder=4))
    bi, bj = np.unravel_index(np.argmax(q), q.shape)
    ax.add_patch(Rectangle((gx + bj * gc, gy + (4 - bi) * gc), gc, gc, fc='none', ec=INK, lw=1.2, zorder=6))
    for k, v in enumerate(lv):
        label(ax, gx + k * gc + gc / 2, gy - 1.3, f'{v:+d}' if v else '0', size=4.8, color=GREY)
        label(ax, gx - 0.6, gy + (4 - k) * gc + gc / 2, f'{v:+d}' if v else '0', size=4.8, color=GREY, ha='right')
    label(ax, gx + 2.5 * gc, gy - 4.2, 'roll cmd (°/s)', size=5.6, color=GREY)
    ax.text(gx + 5 * gc + 1.3, gy + 2.5 * gc, 'pitch cmd (°/s)', fontsize=5.6, color=GREY, rotation=90, ha='center', va='center')
    label(ax, gx + 2.5 * gc, y0 + 26.3, 'Q(s, a): 25 actions', size=7, weight='bold')
    label(ax, gx + 2.5 * gc, y0 + 23.3, 'argmax', size=5.8, color=GREY)
    arrow(ax, 73.6, y0 + 11.2, 79.8, y0 + 11.2)

    # target rates
    box(ax, 108, y0 + 6, 9, 9, fc=F_LEARN, ec=E_LEARN)
    label(ax, 112.5, y0 + 12.3, 'p*', size=7, weight='bold')
    label(ax, 112.5, y0 + 8.6, 'q*', size=7, weight='bold')
    label(ax, 112.5, y0 + 2.8, 'target rates', size=5.8, color=GREY)
    arrow(ax, 106.2, y0 + 10.5, 107.8, y0 + 10.5)
    arrow(ax, 117, y0 + 10.5, 120.5, y0 + 10.5)

    # rate PID
    box(ax, 120.5, y0 + 3, 21, 15, fc=F_FW, ec=E_FW)
    label(ax, 131, y0 + 14.2, 'Rate PID', size=7.5, weight='bold')
    label(ax, 131, y0 + 9.6, 'kp 250 · ki 500 · kd 2.5', size=5.4)
    label(ax, 131, y0 + 6.0, '80 Hz gyro low-pass', size=5.8, color=GREY)
    arrow(ax, 141.5, y0 + 10.5, 144.5, y0 + 10.5)
    # mixer
    box(ax, 144.5, y0 + 5, 11, 11, fc=F_FW, ec=E_FW)
    label(ax, 150, y0 + 10.5, 'Mixer', size=7, weight='bold')
    arrow(ax, 155.5, y0 + 10.5, 158.8, y0 + 10.5)
    # motors
    heights = [0.62, 0.71, 0.58, 0.69]
    for k, hgt in enumerate(heights):
        bx = 159.5 + k * 4.4
        ax.add_patch(Rectangle((bx, y0 + 3), 3.2, 15, fc='white', ec='#9BBFAA', lw=0.5, zorder=3))
        ax.add_patch(Rectangle((bx, y0 + 3), 3.2, 15 * hgt, fc=E_FW, ec='none', zorder=4, alpha=0.85))
        label(ax, bx + 1.6, y0 + 0.8, f'M{k + 1}', size=5.2, color=GREY)
    label(ax, 166.5, y0 + 21.5, '4 motors', size=7, weight='bold')
    # feedback loop
    ax.plot([168, 168, 8.5, 8.5], [y0 - 2.5, y0 - 10.5, y0 - 10.5, y0 + 3.5], color='#888888', lw=0.8, ls=(0, (3, 2)), zorder=2)
    arrow(ax, 8.5, y0 - 4, 8.5, y0 + 3.8, color='#888888', lw=0.8)
    label(ax, 88, y0 - 8.6, 'rigid-body dynamics (PyBullet CF2X in simulation · the real drone over Crazyradio) → new attitude',
          size=6.2, color=GREY, style='italic')

    # ---------------- d: reward and termination ----------------
    ax = sub(0, 46, at=0)
    label(ax, 1, 45, 'd', size=11, weight='bold', ha='left', va='top')
    label(ax, 7, 44.6, 'Reward and termination', size=8, weight='bold', ha='left', va='top')
    box(ax, 1, 1, 87, 38, fc='white', ec='#BBBBBB', lw=0.6, r=1.5, dashed=True, z=1)
    terms = [('tilt', '(|φ|+|θ|) / 120°', '1', F_SENSE, E_SENSE),
             ('rate', '(|p|+|q|) / 2ω_n', '0.1', '#D8EFEC', '#2A9D8F'),
             ('switch', '|Δu| / 180°', '0.05', '#FCEBD0', YELLOW)]
    label(ax, 4, 33.5, 'r_t =', size=8, weight='bold', ha='left')
    for k, (nm, ex, wgt, fc, ec) in enumerate(terms):
        x0 = 14 + k * 24
        label(ax, x0 - 1.8, 33.5, '−', size=9, weight='bold')
        box(ax, x0, 28.5, 21, 10, fc=fc, ec=ec)
        label(ax, x0 + 10.5, 35.6, f'{wgt} × {nm}', size=6.8, weight='bold')
        label(ax, x0 + 10.5, 31.2, ex, size=6.0)
    label(ax, 44, 24.5, 'clipped to [−1, 0]  ·  0 = level and still  ·  −90→+90 switch costs 1, 0→30 costs 0.17', size=6.0, color=GREY)
    # termination
    box(ax, 4, 4, 38, 16, fc='#FBEAEA', ec='#C44E52')
    label(ax, 23, 16.5, 'Failure = firmware tumble rule', size=6.8, weight='bold')
    label(ax, 23, 11.2, 'tilt > 60° for 1 s, or upside down\nfor 0.1 s → r = −1 for every\nremaining step', size=6.0, linespacing=1.2)
    box(ax, 46, 4, 39, 16, fc=F_NEUT, ec=E_NEUT)
    label(ax, 65.5, 16.5, 'Episode', size=6.8, weight='bold')
    label(ax, 65.5, 11.2, '3 s = 150 control steps\nstart: tilt ±30°, rate ±100 °/s\n(uniform random)', size=6.0, linespacing=1.2)

    # ---------------- e: training ----------------
    label(ax, 92, 45, 'e', size=11, weight='bold', ha='left', va='top')
    label(ax, 98, 44.6, 'DQN training (stable-baselines3)', size=8, weight='bold', ha='left', va='top')
    box(ax, 92, 1, 87, 38, fc='white', ec='#BBBBBB', lw=0.6, r=1.5, dashed=True, z=1)
    box(ax, 95, 25, 16, 10, fc=F_SENSE, ec=E_SENSE)
    label(ax, 103, 31.6, 'Simulator', size=6.8, weight='bold')
    label(ax, 103, 28, 'ε-greedy', size=5.8, color=GREY)
    arrow(ax, 111, 30, 116, 30)
    label(ax, 113.5, 36.2, '(s,a,r,s′)', size=5.3, color=GREY)
    # replay buffer
    for k in range(5):
        ax.add_patch(Rectangle((116, 26 + k * 1.9), 15, 1.6, fc='#EDEDED' if k % 2 else '#DADADA', ec='white', lw=0.4, zorder=3))
    label(ax, 123.5, 22.8, 'replay 100k', size=6.3, weight='bold')
    arrow(ax, 131, 30, 136, 30)
    label(ax, 133.5, 36.2, 'batch 64', size=5.3, color=GREY)
    box(ax, 136, 25, 18, 10, fc=F_LEARN, ec=E_LEARN)
    label(ax, 145, 31.6, 'online Q', size=6.8, weight='bold')
    label(ax, 145, 28, 'Adam 5e-4', size=5.8, color=GREY)
    box(ax, 158, 25, 18, 10, fc='#F7F0EB', ec=E_LEARN, dashed=True)
    label(ax, 167, 31.6, 'target Q', size=6.8, weight='bold')
    label(ax, 167, 28, 'copy / 1k steps', size=5.8, color=GREY)
    arrow(ax, 154, 30, 158, 30, style='<|-', color=GREY)
    label(ax, 156, 19.2, 'Huber TD loss: r + 0.99·max Q_tgt(s′) − Q(s, a)', size=5.9)
    # epsilon schedule
    ex0, ey0, ew, eh = 98, 4.5, 34, 9
    ax.add_patch(Rectangle((ex0, ey0), ew, eh, fc='white', ec='#BBBBBB', lw=0.5, zorder=3))
    xs = np.linspace(0, 1, 100)
    eps = np.where(xs < 0.3, 1 - (1 - 0.05) * xs / 0.3, 0.05)
    trace(ax, ex0 + 0.6, ey0 + 0.6, ew - 1.2, eh - 1.2, eps, E_LEARN, lw=1.0, lo=0, hi=1)
    label(ax, ex0 + 0.8, ey0 + eh + 1.3, 'ε: 1.0 → 0.05 over first 30%', size=5.8, color=GREY, ha='left')
    label(ax, ex0 + ew, ey0 - 1.2, '500k steps', size=5.3, color=GREY, ha='right', va='top')
    box(ax, 137, 4, 39, 10, fc=F_NEUT, ec=E_NEUT)
    label(ax, 156.5, 10.6, '3 seeds × 500k steps', size=6.8, weight='bold')
    label(ax, 156.5, 6.8, 'best checkpoint by eval return', size=5.8, color=GREY)

    # legend chips
    for k, (fc, ec, t) in enumerate([(F_SENSE, E_SENSE, 'sensing / state'), (F_LEARN, E_LEARN, 'learned (DQN)'),
                                     (F_FW, E_FW, 'Crazyflie firmware')]):
        lx = 110 + k * 23
        box(axMid, lx, 102.2, 3.2, 2.4, fc=fc, ec=ec, r=0.3)
        label(axMid, lx + 4.4, 103.4, t, size=6, color=GREY, ha='left')
    save(fig, out)


# =====================================================================================
def fig_recovery_definition(out):
    """Illustrative trace that defines the recovery metrics."""
    setup()
    fig, ax = plt.subplots(figsize=(4.2, 2.3))
    t = np.linspace(-0.1, 1.2, 600)
    tilt = np.where(t < 0, 0, 24 * np.exp(-7 * t) * np.sin(np.clip(t, 0, None) * 18 + 0.0).clip(-1, 1) ** 2)
    tilt = np.where(t < 0, 0, 25 * (t / 0.06) * np.exp(1 - t / 0.06))
    tilt = tilt + np.where(t > 0, 2.6 * np.exp(-((t - 0.45) / 0.11) ** 2) + 0.9 / (1 + np.exp(-(t - 0.6) / 0.05)), 0)
    ax.axhspan(0, 5, color=GREEN, alpha=0.10, lw=0)
    ax.axhspan(0, 2, color=GREEN, alpha=0.12, lw=0)
    ax.plot(t, tilt, color=INK, lw=1.2)
    ax.axvline(0, color=GREY, ls='--', lw=0.7)
    tr = float(t[np.argmax((t > 0.1) & (tilt < 5))])
    ax.axvspan(tr, tr + 0.3, color=PID, alpha=0.10, lw=0)
    ax.annotate('', xy=(tr, 3.4), xytext=(0, 3.4), arrowprops=dict(arrowstyle='<->', lw=0.7, color=PID))
    ax.text(tr / 2, 4.1, 'recovery time', color=PID, ha='center', va='bottom', fontsize=7)
    ax.text(tr + 0.15, 17.5, 'hold 0.3 s\n|tilt| ≤ 5°\n|rate| ≤ 30 °/s', color=PID, ha='center', fontsize=6.3, linespacing=1.15)
    ax.text(1.18, 5.4, '5° band', fontsize=6.3, ha='right', color=GREEN)
    ax.text(1.18, 2.3, '2° (strict)', fontsize=6.3, ha='right', color=GREEN)
    ax.annotate('peak tilt', xy=(0.06, 25), xytext=(0.2, 23), fontsize=6.5, arrowprops=dict(arrowstyle='-', lw=0.5))
    ax.annotate('leftover tilt\n(mean, last 0.5 s)', xy=(1.0, 1.0), xytext=(0.82, 9), fontsize=6.3, ha='center',
                arrowprops=dict(arrowstyle='-', lw=0.5))
    ax.text(0.01, 26.5, 'disturbance  t = 0', fontsize=6.5, color=GREY)
    ax.set_xlim(-0.1, 1.2); ax.set_ylim(0, 28)
    ax.set_xlabel('time after disturbance (s)'); ax.set_ylabel('tilt (deg)')
    save(fig, out)


# =====================================================================================
def fig_sim2real_pipeline(out):
    setup()
    fig = plt.figure(figsize=(7.2, 2.75))
    ax = fig.add_axes([0, 0, 1, 1])
    blank(ax, (0, 180), (0, 68.75))
    label(ax, 1, 67.5, 'a', size=11, weight='bold', ha='left', va='top')
    label(ax, 7, 67.1, 'Hardware bring-up (each link checked before flight)', size=8, weight='bold', ha='left', va='top')
    steps = [('1', 'Sensor signs', 'no propellers', 'pitch sign inverted\n→ fixed'),
             ('2', 'Live dry run', 'no propellers', '50.0 Hz · 5 ms age\n0.6 ms / decision'),
             ('3', 'Command check', 'thrust 0', 'all directions\ncorrect'),
             ('4', 'Flight', 'PID take-off → DQN', 'DQN flipped\nafter 4.6 s')]
    for k, (n, h, tag, res) in enumerate(steps):
        x0 = 3 + k * 21.5
        fc, ec = (F_NEUT, E_NEUT) if k < 3 else ('#FBEAEA', '#C44E52')
        box(ax, x0, 20, 19, 36, fc=fc, ec=ec)
        ax.add_patch(Circle((x0 + 4, 51.5), 2.6, fc=ec, ec='none', zorder=4))
        label(ax, x0 + 4, 51.5, n, size=7, color='white', weight='bold')
        label(ax, x0 + 9.5, 44.5, h, size=6.8, weight='bold')
        label(ax, x0 + 9.5, 40.8, tag, size=5.6, color=GREY, style='italic')
        label(ax, x0 + 9.5, 29.5, res, size=6.0, linespacing=1.2, color='#C44E52' if k == 3 else INK)
        if k < 3:
            arrow(ax, x0 + 19, 38, x0 + 21.5, 38, ms=5)
    label(ax, 45, 13, 'Crazyflie 2.1 · Crazyradio PA · cflib · logs at 100 Hz', size=6.2, color=GREY)

    label(ax, 92, 67.5, 'b', size=11, weight='bold', ha='left', va='top')
    label(ax, 98, 67.1, 'Calibrating the simulator from the flight log', size=8, weight='bold', ha='left', va='top')
    blocks = [(93, 'Flight log', 'PID hover\n100 Hz', F_SENSE, E_SENSE),
              (110.5, '3 features', 'gyro RMS\ntilt RMS\nmain freq.', F_SENSE, E_SENSE),
              (128, '972 sims', '7 settings,\nevery combo', F_FW, E_FW),
              (145.5, 'Closest', 'match the\n3 features', F_FW, E_FW),
              (163, 'Validate', 'DQN flips\nlike real?', F_LEARN, E_LEARN)]
    for k, (x0, h, sub, fc, ec) in enumerate(blocks):
        box(ax, x0, 26, 14.5, 26, fc=fc, ec=ec)
        label(ax, x0 + 7.25, 47.5, h, size=6.8, weight='bold')
        label(ax, x0 + 7.25, 36, sub, size=5.8, linespacing=1.2)
        if k < 4:
            arrow(ax, x0 + 14.5, 39, x0 + 17.5, 39, ms=5)
    label(ax, 135.5, 17.5, 'delay · motor lag · gyro noise · turbulence (size, speed) · battery headroom · motor mismatch',
          size=5.8, color=GREY)
    label(ax, 135.5, 11, '3 × 2 × 2 × 3 × 3 × 3 × 3 = 972', size=6.3, weight='bold', color=E_FW)
    save(fig, out)


if __name__ == '__main__':
    import sys
    log = sys.argv[1]
    fig_architecture(log, 'fig_architecture.png')
    fig_recovery_definition('fig_recovery_def.png')
    fig_sim2real_pipeline('fig_sim2real.png')
