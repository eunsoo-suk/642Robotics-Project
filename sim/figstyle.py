"""Shared figure style for the MSML642 project figures (Nature-like, colour-blind safe)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Polygon

# Okabe-Ito based palette
PID = '#2F5597'          # firmware PID
DQN = '#C55A11'          # our DQN
GREEN = '#009E73'
YELLOW = '#E69F00'
SKY = '#56B4E9'
PURPLE = '#CC79A7'
INK = '#222222'
GREY = '#777777'
LIGHT = '#E6E6E6'
# soft fills for schematic blocks
F_SENSE, E_SENSE = '#E3ECF7', '#5A7FB5'     # sensing / state
F_LEARN, E_LEARN = '#FBE3D6', '#D55E00'     # learned (DQN)
F_FW, E_FW = '#DDF0E7', '#2E8B57'           # Crazyflie firmware
F_NEUT, E_NEUT = '#F2F2F2', '#8A8A8A'

def setup():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 12, 'axes.titlesize': 12.5, 'axes.labelsize': 12,
        'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 11,
        'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.03, 'mathtext.default': 'regular',
    })

def panel(ax_or_fig, letter, x, y, **kw):
    """Bold lowercase panel letter (in figure or axes fraction / data coords)."""
    tgt = ax_or_fig
    tgt.text(x, y, letter, fontsize=11, fontweight='bold', va='top', ha='left', color=INK, **kw)

# ---------- schematic primitives (data coordinates of a blank axes) ----------
def box(ax, x, y, w, h, fc=F_NEUT, ec=E_NEUT, lw=0.8, r=0.6, z=2, dashed=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec,
                       lw=lw, zorder=z, ls='--' if dashed else '-')
    ax.add_patch(p)
    return p

def label(ax, x, y, s, size=7.5, color=INK, weight='normal', ha='center', va='center', style='normal', z=5, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, style=style, zorder=z, **kw)

def arrow(ax, x0, y0, x1, y1, color='#555555', lw=0.9, style='-|>', ms=7, z=3, ls='-', conn=None):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                        zorder=z, linestyle=ls, shrinkA=0, shrinkB=0,
                        connectionstyle=conn or 'arc3,rad=0')
    ax.add_patch(a)
    return a

def bracket(ax, x0, x1, y, text, color, h=1.2, size=7):
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color=color, lw=0.8, zorder=3)
    label(ax, (x0 + x1) / 2, y + 1.3, text, size=size, color=color, weight='bold')

def cells(ax, x, y, n, cw, ch, colors, texts=None, ec='white', size=6.5, tcolor=INK, vertical=False):
    """Row (or column) of tensor cells."""
    for i in range(n):
        xi, yi = (x, y - i * ch) if vertical else (x + i * cw, y)
        ax.add_patch(Rectangle((xi, yi), cw, ch, fc=colors[i % len(colors)], ec=ec, lw=0.6, zorder=4))
        if texts:
            label(ax, xi + cw / 2, yi + ch / 2, texts[i], size=size, color=tcolor, z=6)

def blank(ax, xlim, ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect('equal'); ax.axis('off')

def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print('saved', path)
