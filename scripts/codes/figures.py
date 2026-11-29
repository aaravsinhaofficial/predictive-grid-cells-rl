"""Figures of the code-variation experiment.

Reads results/code_variations/summary.json and data/*.csv (written by
scripts/codes/analyse.py) and writes results/code_variations/figures/*.png and .svg.

  python -m scripts.codes.figures [--only codes,recorded,rooms,inputs,open,door,lattice,curves,learned,trained,page,lstm]

'page' draws the figures of results/trainable_grid/README.md (trainable spacing and orientation on its own page).
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
from matplotlib import font_manager as fm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from code.codes_var import GridPopulation  # noqa: E402
from code.codes_data import GARDNER_PGC_SHIFT_CM, GARDNER_SHIFT_FRAC, GARDNER_SHIFT_M  # noqa: E402
from code.env import BOX_COLOR, PART_COLOR, WALL_COLORS, room_spec  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'code_variations')
for f in glob.glob(os.path.expanduser('~/.local/share/fonts/Times*.TTF')):
  fm.fontManager.addfont(f)
HAVE_TNR = any(f.name == 'Times New Roman' for f in fm.fontManager.ttflist)
# Colours (checked with the palette validator: colour-blind separation and contrast).
BLUE, ORANGE, TEAL, VIOLET = '#2a78d6', '#eb6834', '#00a888', '#8a4fd0'
INK, INK2, GRID, GREY = '#0b0b0b', '#52514e', '#e4e2dc', '#9a9893'
RAMP = ['#84b9f3', '#519ced', '#2370cd', '#0f4a96']        # modules, fine to coarse
GOAL = '#1baf7a'
plt.rcParams.update({
    'font.family': 'Times New Roman' if HAVE_TNR else 'TeX Gyre Termes', 'mathtext.fontset': 'stix',
    'font.size': 11, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'legend.frameon': False, 'savefig.dpi': 220, 'figure.facecolor': 'white',
    'axes.facecolor': 'white', 'svg.fonttype': 'none'})
HALF = 1.25
SPACING = [40.0, 56.8, 80.656, 114.53]
SHORT = {
    'gc100': 'grid only', 'u20': '20 cm', 'prop10': '10 % of\nspacing', 'prop27': '27 % of\nspacing',
    'gard': 'lab\nrecordings', 'mec': 'Ouchi &\nFujisawa', 'rand': 'random\n0 to 40 cm', 'two': '10 and\n30 cm',
    'side': '20 cm\nsideways', 'lr30': '30° left\nor right', 'p100': 'all cells\n20 cm',
    'gcvar': 'spacing +\norientation\nspread', 'gcvar3': 'spread\n× 3', 'gcshear': 'sheared', 'gcjit': 'moved\nfields',
    'mecreal': 'Ouchi &\nFujisawa\n+ all three', 'm1': 'one\nmodule', 'm1var': 'one module\n+ spread', 'none': 'no code'}
HAS_PGC = {'u20', 'prop10', 'prop27', 'gard', 'mec', 'rand', 'two', 'side', 'lr30', 'p100', 'mecreal'}


def colour(code):
  return GREY if code == 'none' else ORANGE if code in HAS_PGC else BLUE


def save(fig, name, out=None):
  out = os.path.join(out or OUT, 'figures')
  os.makedirs(out, exist_ok=True)
  for ext in ('png', 'svg'):
    fig.savefig(os.path.join(out, f'{name}.{ext}'), bbox_inches='tight')
  plt.close(fig)
  print('wrote', os.path.join(out, name + '.png'))


def summary():
  return json.load(open(os.path.join(OUT, 'summary.json')))


def read_csv(name):
  with open(os.path.join(OUT, 'data', name)) as f:
    return list(csv.DictReader(f))


# ------------------------------------------------------------- 1. the codes
def population(code, seed=1):
  kw = dict(seed=seed, pgc_frac=0.33)
  if code == 'prop10':
    kw.update(pgc_shift_rule='spacing', pgc_shift_frac=0.10)
  elif code == 'prop27':
    kw.update(pgc_shift_rule='spacing', pgc_shift_frac=0.27)
  elif code == 'mec':
    kw.update(pgc_shift_dist='tnorm', pgc_shift_dist_args=[0.27, 0.11, 0.01, 0.5])
  elif code == 'gard':
    kw.update(pgc_shift_dist='empm', pgc_shift_dist_args=list(GARDNER_SHIFT_M))
  elif code == 'rand':
    kw.update(pgc_shift_dist='unif', pgc_shift_dist_args=[0.0, 0.4])
  elif code == 'two':
    kw.update(pgc_shift_dist='set', pgc_shift_dist_args=[0.1, 0.3])
  return GridPopulation(**kw)


def cell_fields(pop, cell, res=260):
  """Centres of the firing fields of one cell in the room: the local maxima of its rate map (metres)."""
  from scipy import ndimage
  r = pop.ratemaps(res=res, half=HALF, shift_scale=0.0)[cell]
  mx = ndimage.maximum_filter(r, size=9)
  ii, jj = np.where((r == mx) & (r > 0.55))
  xs = np.linspace(-HALF, HALF, res)
  return xs[ii], xs[jj]


def fig_codes():
  """What each code changes: look-aheads per module (top), direction and lattice (bottom)."""
  codes = ['u20', 'prop10', 'prop27', 'gard', 'mec', 'rand', 'two']
  titles = {'u20': '20 cm', 'prop10': '10 % of spacing', 'prop27': '27 % of spacing', 'gard': 'lab recordings',
            'mec': 'Ouchi & Fujisawa', 'rand': 'random 0 to 40 cm', 'two': '10 and 30 cm'}
  fig = plt.figure(figsize=(11.0, 5.2))
  gs = fig.add_gridspec(2, 7, height_ratios=[1.0, 1.0], hspace=0.55, wspace=0.28)
  rng = np.random.default_rng(0)
  for j, code in enumerate(codes):
    ax = fig.add_subplot(gs[0, j])
    p = population(code)
    sh = p.shift.numpy() * 100
    pg = p._np['is_pgc']
    for m in range(4):
      v = sh[(p.module == m) & pg]
      ax.scatter(m + rng.uniform(-0.22, 0.22, len(v)), v, s=7, color=ORANGE, alpha=0.55, lw=0)
      ax.plot([m - 0.33, m + 0.33], [SPACING[m] / 2] * 2, color=GREY, lw=0.8)
    ax.set_ylim(-2, 60)
    ax.set_xlim(-0.6, 3.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels(['40', '57', '81', '115'], fontsize=8.5)
    ax.set_title(titles[code], fontsize=10.5, color=INK)
    if j == 0:
      ax.set_ylabel('look-ahead (cm)')
    else:
      ax.set_yticklabels([])
    if j == 3:
      ax.set_xlabel('grid spacing of the module (cm)')
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)

  # direction of the look-ahead
  ax = fig.add_subplot(gs[1, 0:3])
  ax.set_xlim(-0.55, 4.0)
  ax.set_ylim(-0.95, 0.85)
  ax.set_aspect('equal')
  ax.axis('off')
  for k, (name, vecs) in enumerate([('ahead', [(0, 0.55)]), ('sideways', [(-0.55, 0)]),
                                    ('30° left or right', [(-0.275, 0.476), (0.275, 0.476)])]):
    x0 = 0.25 + 1.55 * k
    ax.plot([x0, x0], [-0.42, 0.72], color=GRID, lw=1.2)
    ax.plot([x0], [0], 'o', ms=7, color=INK2)
    for dx, dy in vecs:
      ax.annotate('', xy=(x0 + dx, dy), xytext=(x0, 0),
                  arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=2.0, shrinkA=3, shrinkB=0))
    ax.text(x0, -0.6, name, ha='center', va='top', fontsize=10.5, color=INK)
  ax.text(0.33, 0.6, 'direction\nof travel', ha='left', va='center', fontsize=8.5, color=INK2)

  # lattice variations: firing fields of example cells (module 3, spacing 81 cm)
  fields = cell_fields
  base = GridPopulation(seed=1, pgc_frac=0.0)
  cells = [i for i in range(512) if base.module[i] == 2][:3]
  panels = [('regular grid', base, None),
            ('spacing + orientation\nspread', GridPopulation(seed=1, pgc_frac=0.0, spacing_sd=0.06, orient_sd_deg=1.0), 'spread'),
            ('sheared', GridPopulation(seed=1, pgc_frac=0.0, lattice_shear=0.13), None),
            ('moved fields', GridPopulation(seed=1, pgc_frac=0.0, field_jitter=0.06), None)]
  for k, (title, pop, kind) in enumerate(panels):
    ax = fig.add_subplot(gs[1, 3 + k])
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
      s.set_visible(True)
      s.set_color(INK2)
    c = cells[0]
    bx, by = fields(base, c)
    ax.scatter(bx, by, s=46, facecolors='none', edgecolors=GREY, lw=0.9)
    if kind == 'spread':
      # three cells of the module, each moved so that its field nearest the centre sits on the centre
      for cc, col in zip(cells, RAMP[1:]):
        x, y = fields(pop, cc)
        k0 = np.argmin(x ** 2 + y ** 2)
        b0 = np.argmin(bx ** 2 + by ** 2)
        ax.scatter(x - x[k0] + bx[b0], y - y[k0] + by[b0], s=13, color=col, lw=0)
    elif k > 0:
      x, y = fields(pop, c)
      ax.scatter(x, y, s=15, color=BLUE, lw=0)
    else:
      ax.scatter(bx, by, s=15, color=BLUE, lw=0)
    ax.set_title(title, fontsize=10.5, color=INK)
  save(fig, 'codes')


# ------------------------------------------------- 2. recorded look-aheads
def fig_recorded():
  from scipy import stats
  fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3), gridspec_kw=dict(wspace=0.28))
  cm = np.array([s for v in GARDNER_PGC_SHIFT_CM.values() for s in v], float)
  ax = axes[0]
  bins = np.arange(0, 58, 2) + 1.0
  ax.hist(cm, bins=bins, color=TEAL, alpha=0.9, rwidth=0.86, label='lab analysis of the Gardner\nrecordings, 108 cells')
  x = np.linspace(0, 56, 300)
  scale = len(cm) * 2.0
  ax.plot(x, scale * stats.norm.pdf(x, 22.5, 10.2), color=VIOLET, lw=2.0,
          label='Ouchi & Fujisawa (bell curve with\ntheir average and spread)')
  ax.set_xlabel('look-ahead of a predictive grid cell (cm)')
  ax.set_ylabel('cells')
  ax.legend(fontsize=9, loc='upper right')
  ax.set_xlim(0, 56)
  ax = axes[1]
  fr = np.array(GARDNER_SHIFT_FRAC)
  b = np.arange(0, 0.56, 0.025)
  ax.hist(fr, bins=b, color=TEAL, alpha=0.9, rwidth=0.86)
  x = np.linspace(0, 0.55, 300)
  ax.plot(x, len(fr) * 0.025 * stats.norm.pdf(x, 0.27, 0.11), color=VIOLET, lw=2.0)
  ymax = ax.get_ylim()[1]
  for v, t in ((0.10, '10 %'), (0.27, '27 %')):
    ax.plot([v, v], [0, ymax * 0.93], color=INK2, lw=0.9)
    ax.text(v, ymax * 0.95, t, ha='center', va='bottom', fontsize=9.5, color=INK)
  ax.set_xlabel('look-ahead as a fraction of grid spacing')
  ax.set_xlim(0, 0.55)
  save(fig, 'recorded_shifts')


# ---------------------------------------------------------------- 3. rooms
def draw_room(ax, layout, lw=2.4):
  ax.set_xlim(-HALF - 0.06, HALF + 0.06)
  ax.set_ylim(-HALF - 0.06, HALF + 0.06)
  ax.set_aspect('equal')
  ax.axis('off')
  ends = [((HALF, -HALF), (HALF, HALF)), ((-HALF, HALF), (HALF, HALF)),
          ((-HALF, -HALF), (-HALF, HALF)), ((-HALF, -HALF), (HALF, -HALF))]
  for (p, q), c in zip(ends, WALL_COLORS):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=c, lw=lw, solid_capstyle='butt')
  for k, b in enumerate(room_spec(layout)['boxes']):
    if abs(b[0]) < 50:
      ax.add_patch(plt.Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], lw=0,
                                 color=[x * 0.8 for x in PART_COLOR] if k < 2 else BOX_COLOR))


def fig_rooms():
  fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.9))
  for ax, layout, title, goal, agent, hd in ((axes[0], 'open', 'open room', (0.55, -0.45), (-0.5, 0.35), -0.6),
                                              (axes[1], 'DO1', 'door room', (-0.85, 0.55), (0.1, -0.75), 2.6)):
    draw_room(ax, layout)
    ax.add_patch(plt.Circle(goal, 0.30, color=GOAL, alpha=0.30, lw=0))
    ax.add_patch(plt.Circle(goal, 0.30, fill=False, color=GOAL, lw=1.3))
    ax.plot(*agent, 'o', ms=6, color=INK)
    ax.annotate('', xy=(agent[0] + 0.2 * np.cos(hd), agent[1] + 0.2 * np.sin(hd)), xytext=agent,
                arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=1.8, shrinkA=0, shrinkB=0))
    ax.set_title(title, fontsize=11, color=INK)
  save(fig, 'rooms')


# --------------------------------------------------------------- 4. inputs
def fig_inputs():
  parts = [('vision', 256, '#a9a7a1'), ('code, now', 512, '#77756f'), ('code at the goal', 512, '#4f4e4a'),
           ('last action', 6, INK), ('last reward', 1, INK)]
  fig, ax = plt.subplots(figsize=(8.2, 1.25))
  x = 0
  for name, n, c in parts:
    ax.barh(0, n - 4, left=x + 2, height=0.5, color=c, lw=0)
    if n > 50:
      ax.text(x + n / 2, 0, f'{name}\n{n}', ha='center', va='center', fontsize=10, color='white')
    x += n
  ax.annotate('last action 6\nlast reward 1', xy=(1284, 0.26), xytext=(1284, 0.62), ha='right', fontsize=9.5,
              color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.7))
  ax.text(-12, 0, '1,287\ninputs', ha='right', va='center', fontsize=10.5, color=INK)
  ax.annotate('', xy=(1420, 0), xytext=(1296, 0), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.2))
  ax.text(1430, 0, 'LSTM\n256 units', ha='left', va='center', fontsize=10.5, color=INK)
  ax.set_xlim(-130, 1560)
  ax.set_ylim(-0.4, 0.9)
  ax.axis('off')
  save(fig, 'lstm_inputs')


# ----------------------------------------------------- 5. scores by code
def score_panel(fig, gs_top, gs_bot, blk, codes, ref, ylabel, show_ref_lines=True):
  ax = fig.add_subplot(gs_top)
  codes = [c for c in codes if c in blk['codes'] and blk['codes'][c]['n']]
  for i, c in enumerate(codes):
    g = blk['codes'][c]
    v = np.array(list(g['seeds'].values()))
    ax.scatter(np.full(len(v), i) + np.linspace(-0.16, 0.16, len(v)), v, s=13, color=colour(c), alpha=0.55, lw=0)
    ax.plot([i - 0.27, i + 0.27], [g['mean']] * 2, color=colour(c), lw=2.6, solid_capstyle='round')
    if g['sem'] is not None:
      ax.plot([i, i], [g['mean'] - g['sem'], g['mean'] + g['sem']], color=colour(c), lw=1.1)
  if show_ref_lines:
    for r, col in (('gc100', BLUE), ('u20', ORANGE)):
      if r in blk['codes'] and blk['codes'][r]['mean'] is not None:
        ax.axhline(blk['codes'][r]['mean'], color=col, lw=0.7, alpha=0.6, zorder=0)
  ax.set_xticks(range(len(codes)))
  ax.set_xticklabels([])
  ax.set_xlim(-0.6, len(codes) - 0.4)
  ax.set_ylabel(ylabel)
  ax.grid(axis='y', color=GRID, lw=0.6)
  ax.set_axisbelow(True)
  axb = fig.add_subplot(gs_bot, sharex=ax)
  axb.axhline(0, color=INK2, lw=0.8)
  for i, c in enumerate(codes):
    t = blk['vs'].get(ref, {}).get(c)
    if c in (ref, 'none') or t is None or t.get('diff') is None:
      continue
    d = np.array(t['seeds'])
    axb.scatter(np.full(len(d), i) + np.linspace(-0.16, 0.16, len(d)), d, s=11, color=colour(c), alpha=0.5, lw=0)
    axb.plot([i - 0.27, i + 0.27], [t['diff']] * 2, color=colour(c), lw=2.6, solid_capstyle='round')
    if t.get('ci95') is not None:
      axb.plot([i, i], [t['diff'] - t['ci95'], t['diff'] + t['ci95']], color=INK, lw=1.1)
  axb.set_xticks(range(len(codes)))
  axb.set_xticklabels([SHORT.get(c, c) for c in codes], fontsize=9.5)
  axb.tick_params(axis='x', length=0)
  axb.set_ylabel(f'difference to\n"{SHORT[ref].replace(chr(10), " ")}"')
  axb.grid(axis='y', color=GRID, lw=0.6)
  axb.set_axisbelow(True)
  plt.setp(ax.get_xticklabels(), visible=False)
  return ax, axb


def fig_scores(S, env, mark, codes, name, ref='u20', width=None):
  blk = S[env].get(str(mark))
  if not blk:
    print(f'no data for {env} at {mark} M')
    return
  codes = [c for c in codes if c in blk['codes']]
  fig = plt.figure(figsize=(width or (1.6 + 0.92 * len(codes)), 4.6))
  gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.12)
  score_panel(fig, gs[0], gs[1], blk, codes, ref, 'score')
  save(fig, name)


# ---------------------------------------------------- 6. learning curves
def curves_by(rows, env, arm, codes):
  out = {}
  for r in rows:
    code, e, a, seed = r['run'].rsplit('_', 3)[0], r['run'].split('_')[-3], r['run'].split('_')[-2], r['run'].split('_')[-1]
    if e != env or a != arm or code not in codes:
      continue
    out.setdefault(code, {}).setdefault(seed, {})[int(r['frames_hi_M'])] = float(r['training_score'])
  return out


def draw_curves(ax, data, codes, cols, labels, min_agents=3):
  for c in codes:
    if c not in data:
      continue
    xs = sorted(set.union(*[set(v) for v in data[c].values()]))
    x, m, s = [], [], []
    for xx in xs:
      v = [d[xx] for d in data[c].values() if xx in d]
      if len(v) >= min(min_agents, len(data[c])):
        x.append(xx - 5)
        m.append(np.mean(v))
        s.append(np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
    if not x:
      continue
    x, m, s = np.array(x), np.array(m), np.array(s)
    ax.fill_between(x, m - s, m + s, color=cols[c], alpha=0.12, lw=0)
    ax.plot(x, m, color=cols[c], lw=2.0, solid_capstyle='round')
    ax.plot([x[-1]], [m[-1]], 'o', ms=4.5, color=cols[c])
  ax.grid(axis='y', color=GRID, lw=0.6)
  ax.set_axisbelow(True)


def fig_curves(S):
  rows = read_csv('curves.csv')
  cols = dict(gc100=BLUE, u20=ORANGE, prop10=TEAL, mec=VIOLET, none=GREY)
  labels = dict(gc100='grid only', u20='20 cm', prop10='10 % of spacing', mec='Ouchi & Fujisawa', none='no code')
  fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), gridspec_kw=dict(wspace=0.42))
  for ax, env, title, codes in ((axes[0], 'open', 'open room', ['gc100', 'u20', 'prop10', 'mec']),
                                (axes[1], 'door', 'door room', ['none', 'gc100', 'u20', 'prop10', 'mec'])):
    data = curves_by(rows, env, 'ffb', codes)
    xmax = max([max(d) for v in data.values() for d in v.values()] or [600])
    ax.set_xlim(0, xmax)
    ymax = max([max(d.values()) for v in data.values() for d in v.values()] or [1])
    ax.set_ylim(0, ymax * 0.95)
    draw_curves(ax, data, codes, cols, labels)
    ax.set_title(title, fontsize=11, color=INK, loc='left')
    ax.set_xlabel('training frames (million)')
    ax.set_ylabel('score')
    handles = [plt.Line2D([], [], color=cols[c], lw=2.0, label=labels[c]) for c in codes if c in data]
    ax.legend(handles=handles, fontsize=9, loc='lower right', handlelength=1.4)
  save(fig, 'curves')


def fig_spread_curves(S):
  """Score over training for the codes with and without spread: three small panels with one y axis.
  Blue: no predictive cells, orange: predictive cells; darker = more spread. Lines are named at their right end."""
  rows = read_csv('curves.csv')
  DARK, DARKER, BROWN = '#0f4a96', '#082a57', '#9a3412'
  panels = [('four modules', [('gc100', BLUE, 'grid only'), ('gcvar', DARK, 'spread'), ('gcvar3', DARKER, 'spread × 3')]),
            ('one module', [('m1', BLUE, 'no spread'), ('m1var', DARK, 'spread')]),
            ('Ouchi & Fujisawa look-aheads', [('mec', ORANGE, 'regular grid'), ('mecreal', BROWN, 'spread, shear and\nmoved fields')])]
  fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5), sharey=True, gridspec_kw=dict(wspace=0.10))
  ymax, xmax = 1.0, 300
  datas = []
  for _, lines in panels:
    d = curves_by(rows, 'open', 'ffb', [c for c, _, _ in lines])
    datas.append(d)
    for v in d.values():
      for dd in v.values():
        ymax, xmax = max(ymax, max(dd.values())), max(xmax, max(dd))
  for ax, (title, lines), data in zip(axes, panels, datas):
    cols = {c: col for c, col, _ in lines}
    draw_curves(ax, data, [c for c, _, _ in lines], cols, None)
    ends = []
    for c, col, lab in lines:
      if c not in data:
        continue
      xs = sorted(set.union(*[set(v) for v in data[c].values()]))
      full = [x for x in xs if sum(x in d for d in data[c].values()) >= min(3, len(data[c]))]
      if full:
        ends.append([np.mean([d[full[-1]] for d in data[c].values() if full[-1] in d]), full[-1] - 5, lab, col])
    ends.sort(key=lambda e: e[0])
    gap = 0.085 * ymax                       # keep the names apart when two lines end close together
    for i in range(1, len(ends)):
      ends[i].append(max(ends[i][0], ends[i - 1][-1] + gap) if len(ends[i - 1]) > 4 else max(ends[i][0], ends[i - 1][0] + gap))
    for i, e in enumerate(ends):
      ypos = e[4] if len(e) > 4 else e[0]
      ax.text(e[1] + 0.02 * xmax, ypos, e[2], ha='left', va='center', fontsize=9.5, color=INK, linespacing=0.95)
    ax.set_xlim(0, xmax * 1.36)
    ax.set_xticks([x for x in (0, 100, 200, 300, 400, 500, 600) if x <= xmax])
    ax.set_ylim(0, ymax * 1.02)
    ax.set_title(title, fontsize=11, color=INK, loc='left')
    ax.set_xlabel('training frames (million)')
    if xmax > 320:
      ax.axvline(300, color=GREY, lw=0.8, ls=(0, (2, 2)), zorder=0)
  axes[0].set_ylabel('score')
  save(fig, 'spread_curves')


# ------------------------------------------------ 7. trainable look-aheads
def fig_learned(S):
  rows = read_csv('learned_lookaheads.csv')
  if not rows:
    print('no learned look-aheads yet')
    return
  data = {}
  for r in rows:
    key = (r['start'], r['room'])
    data.setdefault(key, {}).setdefault(r['seed'], []).append(
        [float(r['frames_M'])] + [float(r[f'module{m}_cm']) for m in range(1, 5)])
  fig, axes = plt.subplots(2, 4, figsize=(11.0, 5.0), sharex=True, gridspec_kw=dict(hspace=0.28, wspace=0.26))
  for i, room in enumerate(('open', 'door')):
    for m in range(4):
      ax = axes[i, m]
      for frac, ls in ((0.10, (0, (1, 2))), (0.27, (0, (4, 2)))):
        ax.axhline(frac * SPACING[m], color=GREY, lw=0.9, ls=ls, zorder=0)
      for start, col, lab in (('lzero', BLUE, 'start at 0 cm'), ('lu20', ORANGE, 'start at 20 cm'),
                              ('lzeroX', GREY, None), ('lu20X', GREY, None)):
        runs = data.get((start, room), {})
        for seed, tr in runs.items():
          a = np.array(tr)
          ax.plot(a[:, 0], a[:, 1 + m], color=col, lw=0.9 if start.endswith('X') else 1.5,
                  alpha=0.9 if start.endswith('X') else 0.75)
      ax.grid(axis='y', color=GRID, lw=0.6)
      ax.set_axisbelow(True)
      if i == 0:
        ax.set_title(f'module with {SPACING[m]:.0f} cm spacing', fontsize=10.5, color=INK)
      if m == 0:
        ax.set_ylabel(f'{room} room\nlook-ahead (cm)')
      if i == 1:
        ax.set_xlabel('training frames (million)')
  handles = [plt.Line2D([], [], color=BLUE, lw=1.6, label='start at 0 cm'),
             plt.Line2D([], [], color=ORANGE, lw=1.6, label='start at 20 cm'),
             plt.Line2D([], [], color=GREY, lw=1.0, label='control: gradient sign scrambled'),
             plt.Line2D([], [], color=GREY, lw=0.9, ls=(0, (1, 2)), label='10 % of spacing'),
             plt.Line2D([], [], color=GREY, lw=0.9, ls=(0, (4, 2)), label='27 % of spacing')]
  fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=9.5, bbox_to_anchor=(0.5, -0.045))
  save(fig, 'learned_lookaheads')


# ------------------------------------ 7b. trainable spacing and orientation
# Teal: trained. Grey and dashed: its noise control. Lighter: small steps. Darker: steps three times larger.
TG = dict(lgrid=('#3fbfa6', 'trained,\nsmall steps', '-'), lgridX=('#aeaca6', 'random direction,\nsmall steps', (0, (4, 2))),
          lgrid3=('#00705b', 'trained,\nlarge steps', '-'), lgrid3X=('#6b6964', 'random direction,\nlarge steps', (0, (4, 2))))
TG_ORDER = ('lgridX', 'lgrid', 'lgrid3X', 'lgrid3')


def spread_labels(ax, ends, x, top, line=0.056):
  """Names at the right end of the lines. Every name gets the height of its text (line = height of one text
  line as a fraction of the axis). Names that would overlap are put in one stack, and each stack is centred
  on the mean end of its lines, so no name moves further from its line than it has to."""
  ends = sorted(ends, key=lambda e: e[0])
  y, h = [e[0] for e in ends], [(e[1].count('\n') + 1) * line * top for e in ends]
  lo, hi = 0.0, top * 1.04

  def place(block):
    tot = sum(h[i] for i in block)
    start = min(max(sum(y[i] for i in block) / len(block) - tot / 2, lo), max(hi - tot, lo))
    out = []
    for i in block:
      out.append(start + h[i] / 2)
      start += h[i]
    return out
  blocks, merged = [[i] for i in range(len(y))], True
  while merged:
    merged = False
    for k in range(len(blocks) - 1):
      pa, pb = place(blocks[k]), place(blocks[k + 1])
      if pa[-1] + h[blocks[k][-1]] / 2 > pb[0] - h[blocks[k + 1][0]] / 2 + 1e-9:
        blocks[k:k + 2] = [blocks[k] + blocks[k + 1]]
        merged = True
        break
  ypos = [0.0] * len(y)
  for block in blocks:
    for i, p_ in zip(block, place(block)):
      ypos[i] = p_
  for yy, e in zip(ypos, ends):      # a short piece of the line itself in front of its name
    ax.plot([x, x + 0.055 * x], [yy, yy], color=e[2], ls=e[3], lw=2.0, solid_capstyle='butt', clip_on=False)
    ax.text(x + 0.075 * x, yy, e[1], ha='left', va='center', fontsize=9, color=INK, linespacing=0.92)
  return ypos


def frame_ticks(xmax):
  """Ticks of the training-frames axis: every 100 M for a full run, finer for a run that is still short."""
  step = next(st for st in (10, 20, 50, 100) if xmax / st <= 7)
  return [x for x in range(0, int(xmax) + 2, step)]


def lattice_traj():
  """{code: {seed: [(frames in millions, spacing SD in %, orientation SD in degrees), ...]}} of block tg."""
  path = os.path.join(OUT, 'data', 'learned_lattice.csv')
  traj = {}
  for r in (read_csv('learned_lattice.csv') if os.path.exists(path) else []):
    traj.setdefault(r['code'], {}).setdefault(r['seed'], []).append(
        (float(r['frames_M']), float(r['spacing_sd_percent']), float(r['orientation_sd_deg'])))
  return traj


def spread_panel(ax, traj, codes, col, ylab, xmax, ticks, ref=None, unit=''):
  """The spread within a module over training (col 1: spacing, col 2: orientation): one thin line per agent, a
  thick line for the mean of each arm, names at the right end. ref: the value of a recorded module, drawn as a
  dotted line together with three times that (None: no such lines)."""
  top = max([t[-1][col] for v in traj.values() for t in v.values()] + ([ref * 1.12] if ref else []))
  ends = []
  for code in codes:
    colr, name, ls = TG[code]
    for t in traj[code].values():
      a = np.array(t)
      ax.plot(a[:, 0], a[:, col], color=colr, lw=0.8, alpha=0.45)
    # mean over the runs that have reached each point (at least three of them)
    grid = np.linspace(0, max(t[-1][0] for t in traj[code].values()), 160)
    vals = np.array([np.where(grid <= t[-1][0] + 1e-9, np.interp(grid, np.array(t)[:, 0], np.array(t)[:, col]), np.nan)
                     for t in traj[code].values()])
    ok = (~np.isnan(vals)).sum(0) >= min(3, len(vals))
    mean = np.nanmean(vals[:, ok], 0)
    ax.plot(grid[ok], mean, color=colr, lw=2.3, ls=ls, solid_capstyle='round')
    ends.append([float(mean[-1]), name, colr, ls])
  ypos = spread_labels(ax, ends, xmax * 1.03, top)
  if ref:
    shown = [k for k in (1, 3) if ref * k <= top * 1.02]
    for k in shown:
      ax.plot([0, xmax], [ref * k] * 2, color=INK2, lw=0.8, ls=(0, (1, 2)), zorder=0)
    note = f'dotted: a recorded module ({ref:g}{unit})' + (f'\nand three times that ({3 * ref:g}{unit})' if 3 in shown else '')
    ax.text(0.03, 0.985, note, transform=ax.transAxes, ha='left', va='top', fontsize=8.5, color=INK2, linespacing=1.0)
  ax.set_xlim(0, xmax * 1.48)
  ax.set_xticks(ticks)
  ax.set_ylim(0, max(top, max(ypos or [0])) * 1.16)
  ax.set_xlabel('training frames (million)')
  ax.set_ylabel(ylab)
  ax.grid(axis='y', color=GRID, lw=0.6)
  ax.set_axisbelow(True)


TG_FIXED = [('gc100', BLUE, 'regular grid'), ('gcvar', '#0f4a96', 'fixed spread'), ('gcvar3', '#082a57', 'fixed spread × 3')]


def score_curves(ax, codes, xmax, ticks, ylim=None):
  """Score over training: the fixed codes in blue (darker = more spread) and the arms of block tg, names at the
  right end of the lines."""
  lines = TG_FIXED + [(c, TG[c][0], TG[c][1]) for c in codes]
  data = curves_by(read_csv('curves.csv'), 'open', 'ffb', [c for c, _, _ in lines])
  ymax = max([val for v in data.values() for d in v.values() for xx, val in d.items() if xx - 5 <= xmax + 1] or [1.0])
  ends = []
  for c, colr, lab_ in lines:
    if c not in data:
      continue
    xs = sorted(set.union(*[set(v) for v in data[c].values()]))
    x, m = [], []
    for xx in xs:
      v = [d[xx] for d in data[c].values() if xx in d]
      if len(v) >= min(3, len(data[c])) and xx - 5 <= xmax + 1:      # the fixed codes only as far as these runs have got
        x.append(xx - 5)
        m.append(np.mean(v))
    if x:
      ax.plot(x, m, color=colr, lw=2.0, ls=TG[c][2] if c in TG else '-', solid_capstyle='round')
      ends.append([float(m[-1]), lab_, colr, TG[c][2] if c in TG else '-'])
  ypos = spread_labels(ax, ends, xmax * 1.03, ylim or ymax)
  ax.set_xlim(0, xmax * 1.55)
  ax.set_xticks(ticks)
  ax.set_ylim(0, ylim or max(ymax, max(ypos or [0])) * 1.06)
  ax.set_xlabel('training frames (million)')
  ax.set_ylabel('score')
  ax.grid(axis='y', color=GRID, lw=0.6)
  ax.set_axisbelow(True)


def fig_trained_lattice(S):
  """Block tg. Top: the spread within a module over training, trained against the noise control, for the two
  step sizes. Bottom: the score over training, and the score of every agent against the spread it reached."""
  traj = lattice_traj()
  if not traj:
    print('no runs with trainable spacing and orientation yet')
    return
  fixed = TG_FIXED
  codes = [c for c in TG_ORDER if c in traj]
  fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.4), gridspec_kw=dict(hspace=0.36, wspace=0.34))
  xmax = max(t[-1][0] for v in traj.values() for t in v.values())
  ticks = frame_ticks(xmax)
  for ax, col, ylab, ref, unit in ((axes[0, 0], 1, 'spread of spacing within a module\n(% of the module spacing)', 6.0, ' %'),
                                   (axes[0, 1], 2, 'spread of orientation within a module\n(degrees)', 1.0, '°')):
    spread_panel(ax, traj, codes, col, ylab, xmax, ticks, ref, unit)
  # ---- score over training: fixed codes in blue (darker = more spread), the four arms as above
  score_curves(axes[1, 0], codes, xmax, ticks)
  # ---- score of every agent against the spread it reached (spacing and orientation together)
  ax = axes[1, 1]
  T = S.get('lattice') or {}
  marks = sorted([m for m in T.get('scores', {}).get('open', {})], key=int)
  if marks:
    mark = marks[-1]
    sc, sp = T['scores']['open'][mark], T['spread']['open'][mark]['codes']
    fx, fy = [], []
    for ref, colr, _ in fixed:
      if ref in sc.get('fixed', {}):
        v = list(sc['fixed'][ref]['seeds'].values())
        x0 = T['fixed_spread'][ref]['both']
        ax.scatter(np.full(len(v), x0), v, s=16, color=colr, alpha=0.55, lw=0, zorder=2)
        fx.append(x0)
        fy.append(sc['fixed'][ref]['mean'])
    if len(fx) > 1:
      ax.plot(fx, fy, color=BLUE, lw=1.4, zorder=1)
    for code in codes:
      if code in sc['codes'] and code in sp:
        colr, _, ls = TG[code]
        seeds = sorted(set(sc['codes'][code]['seeds']) & set(sp[code]['both']['seeds']))
        xs = [sp[code]['both']['seeds'][k] for k in seeds]
        ys = [sc['codes'][code]['seeds'][k] for k in seeds]
        trained = not code.endswith('X')
        ax.scatter(xs, ys, s=30, facecolors=colr if trained else 'white', edgecolors=colr, linewidths=1.4, zorder=3)
    handles = [plt.Line2D([], [], marker='o', ls='', ms=5, color=BLUE, alpha=0.7, label='fixed codes (line: their average)')]
    handles += [plt.Line2D([], [], marker='o', ls='', ms=5.5, markerfacecolor=TG[c][0] if not c.endswith('X') else 'white',
                           markeredgecolor=TG[c][0], markeredgewidth=1.4, label=TG[c][1].replace('\n', ' ')) for c in codes]
    # two columns along the bottom, below the lowest agent, so that the legend hides no dot
    ax.legend(handles=handles, fontsize=8, loc='lower center', ncol=2, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25,
              columnspacing=0.8)
    ax.set_xlim(left=-0.8)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('spread at the end of training\n(cm that a field 1 m from the centre is moved)')
    ax.set_ylabel(f'score at {mark} million frames')
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
  else:
    ax.axis('off')
  for ax, title in ((axes[0, 0], 'spacing'), (axes[0, 1], 'orientation'), (axes[1, 0], 'score during training'),
                    (axes[1, 1], 'score against spread, one dot per agent')):
    if ax.axison:
      ax.set_title(title, fontsize=11, color=INK, loc='left')
  save(fig, 'trained_lattice')


def fig_trained_cells(S):
  """Where every cell of the final networks ended: spacing change against orientation change, per step size."""
  cpath = os.path.join(OUT, 'data', 'learned_lattice_cells.json')
  if not os.path.exists(cpath):
    return
  cells = json.load(open(cpath))
  pairs = [(tr, ct) for tr, ct in (('lgrid', 'lgridX'), ('lgrid3', 'lgrid3X'))
           if any(v['code'] in (tr, ct) for v in cells['runs'].values())]
  if not pairs:
    return
  fig, axes = plt.subplots(1, len(pairs), figsize=(4.9 * len(pairs), 4.3), squeeze=False, gridspec_kw=dict(wspace=0.32))
  for ax, (tr, ct) in zip(axes[0], pairs):
    lim_s = lim_o = 1e-6
    for code in (tr, ct):
      xs = np.concatenate([v['s'] for v in cells['runs'].values() if v['code'] == code] or [np.zeros(0)])
      ys = np.concatenate([v['o'] for v in cells['runs'].values() if v['code'] == code] or [np.zeros(0)])
      if len(xs):
        ax.scatter(xs, ys, s=3.0, color=TG[code][0], alpha=0.30 if code == tr else 0.55, lw=0, rasterized=True)
        lim_s, lim_o = max(lim_s, np.abs(xs).max()), max(lim_o, np.abs(ys).max())      # every cell is inside the axes
    ax.set_xlim(-1.06 * lim_s, 1.06 * lim_s)
    ax.set_ylim(-1.06 * lim_o, 1.06 * lim_o)
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel('change of spacing (% of the module spacing)')
    ax.set_ylabel('change of orientation (degrees)')
    ax.set_title('small steps' if tr == 'lgrid' else 'steps three times larger', fontsize=11, color=INK, loc='left')
    handles = [plt.Line2D([], [], marker='o', ls='', ms=5, color=TG[c][0], label=lab_) for c, lab_ in ((tr, 'trained'), (ct, 'random direction'))
               if any(v['code'] == c for v in cells['runs'].values())]
    ax.legend(handles=handles, fontsize=9, loc='upper right', handletextpad=0.2, borderaxespad=0.2)
  save(fig, 'trained_lattice_cells')


# ------------------------------- the page results/trainable_grid (block tg)
PAGE = os.path.join(ROOT, 'results', 'trainable_grid')


def lattice_points(lam, theta, origin=(0.0, 0.0), scale=1.0, turn=0.0, half=HALF):
  """Centres of the firing fields of a grid cell inside the room (metres): the lattice with spacing lam and
  orientation theta through `origin`, then scaled and turned about the centre of the room, which is what a
  spacing and an orientation change do to a cell (code/codes_var.py)."""
  a1 = lam * np.array([np.cos(theta + np.pi / 6), np.sin(theta + np.pi / 6)])
  a2 = lam * np.array([np.cos(theta + np.pi / 2), np.sin(theta + np.pi / 2)])
  n = int(np.ceil(4 * half / lam)) + 2
  i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))
  pts = np.asarray(origin, float)[None] + i.reshape(-1, 1) * a1[None] + j.reshape(-1, 1) * a2[None]
  c, s_ = np.cos(turn), np.sin(turn)
  pts = scale * pts @ np.array([[c, s_], [-s_, c]])
  return pts[(np.abs(pts[:, 0]) <= half) & (np.abs(pts[:, 1]) <= half)]


def fig_page_idea(run='lgrid3_open_ffb_s1', module=2):
  """What training can change. Left: the firing fields of one grid cell, with its spacing and orientation.
  Middle: three cells of one module on the regular grid. Right: the same three cells at the end of training in
  one agent. The three are the cells of that module with a small, a middle and a large change of spacing (the
  16th, 50th and 84th of 100). In the two right panels each pattern is moved so that one field sits on the
  centre of the room."""
  cpath = os.path.join(OUT, 'data', 'learned_lattice_cells.json')
  if not os.path.exists(cpath):
    return
  v = json.load(open(cpath))['runs'].get(run)
  if not v:
    return
  pop = GridPopulation(seed=v['seed'], pgc_frac=0.0)
  lam, th = float(pop.spacings[module]), float(pop.orientation[module])
  idx = np.where(pop.module == module)[0]
  ds, do = np.asarray(v['s'])[idx] / 100.0, np.radians(np.asarray(v['o'])[idx])
  order = np.argsort(ds)
  pick = [int(order[int(round(q * (len(idx) - 1)))]) for q in (0.16, 0.50, 0.84)]
  fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.75), gridspec_kw=dict(wspace=0.08))
  for ax in axes:
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_ in ax.spines.values():
      sp_.set_visible(True)
      sp_.set_color(INK2)
  # ---- one cell: its fields, the spacing and the orientation
  ax = axes[0]
  pts = lattice_points(lam, th, origin=pop._np['phi'][idx[pick[1]]])
  ax.scatter(pts[:, 0], pts[:, 1], s=150, color=RAMP[1], alpha=0.35, lw=0)
  ax.scatter(pts[:, 0], pts[:, 1], s=22, color=RAMP[3], lw=0)
  k0 = int(np.argmin((pts ** 2).sum(1)))                      # the field nearest the centre
  row = np.array([np.cos(th + np.pi / 6), np.sin(th + np.pi / 6)])      # direction of a row of fields
  p0, p1 = pts[k0], pts[k0] + lam * row
  if np.abs(p1).max() > HALF:
    p1 = pts[k0] - lam * row
  ax.plot(*np.stack([p0 - 3 * row, p0 + 3 * row]).T, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=0)
  ax.annotate('', xy=p1, xytext=p0, arrowprops=dict(arrowstyle='<|-|>', color=INK, lw=1.3, shrinkA=5, shrinkB=5))
  nrm = np.array([-row[1], row[0]]) * (1 if row[0] >= 0 else -1)      # the side of the row that points up
  ang = np.degrees(np.arctan2(row[1], row[0])) % 180
  ang = ang if ang < 90 else ang - 180
  ax.text(*((p0 + p1) / 2 + 0.11 * nrm), 'spacing', ha='center', va='center', fontsize=10, color=INK, rotation=ang,
          rotation_mode='anchor')
  ax.text(*((p0 + (p0 - (p1 - p0))) / 2 - 0.11 * nrm), 'orientation', ha='center', va='center', fontsize=10, color=INK,
          rotation=ang, rotation_mode='anchor')
  # ---- three cells of the module, before and after
  sizes, cols = (150, 62, 14), (RAMP[0], RAMP[2], RAMP[3])
  for ax, after in ((axes[1], False), (axes[2], True)):
    for k, sz, col in zip(pick, sizes, cols):
      pts = lattice_points(lam, th, scale=1.0 + ds[k] if after else 1.0, turn=do[k] if after else 0.0)
      if sz > 20:
        ax.scatter(pts[:, 0], pts[:, 1], s=sz, facecolors='none', edgecolors=col, linewidths=1.5)
      else:
        ax.scatter(pts[:, 0], pts[:, 1], s=sz, color=col, lw=0)
  for ax, title in zip(axes, ('one grid cell', 'start: three cells of one module', 'after training: the same three cells')):
    ax.set_title(title, fontsize=11, color=INK, loc='left')
  save(fig, 'what_training_changes', PAGE)
  # the three cells that are drawn, for the caption
  json.dump(dict(run=run, agent=v['seed'], module_cm=round(lam * 100), cells=[int(idx[k]) for k in pick],
                 spacing_change_percent=[round(float(ds[k]) * 100, 1) for k in pick],
                 orientation_change_deg=[round(float(np.degrees(do[k])), 1) for k in pick]),
            open(os.path.join(PAGE, 'figures', 'what_training_changes.json'), 'w'), indent=1)


def fig_page_spread(S):
  """The spread within a module over training: trained against random direction, two step sizes."""
  traj = lattice_traj()
  if not traj:
    return
  codes = [c for c in TG_ORDER if c in traj]
  fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw=dict(wspace=0.34))
  xmax = max(t[-1][0] for v in traj.values() for t in v.values())
  for ax, col, ylab, title in ((axes[0], 1, 'how much the cells of a module differ\n(% of the module spacing)', 'spacing'),
                               (axes[1], 2, 'how much the cells of a module differ\n(degrees)', 'orientation')):
    spread_panel(ax, traj, codes, col, ylab, xmax, frame_ticks(xmax))
    ax.set_title(title, fontsize=11, color=INK, loc='left')
  save(fig, 'spread', PAGE)


def fig_page_cells():
  """How much the spacing of every cell had changed at the end of training: all cells of all agents of an arm,
  trained (filled) against random direction (line), one panel per step size. Wider = the cells differ more;
  further to the right = the spacing grew."""
  cpath = os.path.join(OUT, 'data', 'learned_lattice_cells.json')
  if not os.path.exists(cpath):
    return
  runs = json.load(open(cpath))['runs']
  cells = lambda code: np.concatenate([np.asarray(v['s'], float) for v in runs.values() if v['code'] == code] or [np.zeros(0)])
  pairs = [(tr, ct) for tr, ct in (('lgrid', 'lgridX'), ('lgrid3', 'lgrid3X')) if len(cells(tr)) and len(cells(ct))]
  if not pairs:
    return
  bins = np.arange(-50.0, 50.0 + 1e-9, 2.0)      # the limit of a spacing change is +- 50 %
  fig, axes = plt.subplots(1, len(pairs), figsize=(5.1 * len(pairs), 3.3), squeeze=False, gridspec_kw=dict(wspace=0.2))
  for ax, (tr, ct) in zip(axes[0], pairs):
    top = 0.0
    for code in (tr, ct):
      x = cells(code)
      h = 100.0 * np.histogram(x, bins=bins)[0] / len(x)
      top = max(top, h.max())
      if code == tr:
        ax.stairs(h, bins, fill=True, color=TG[code][0], alpha=0.5, lw=0)
        ax.stairs(h, bins, color=TG[code][0], lw=1.3)
      else:
        ax.stairs(h, bins, color=INK2, lw=1.5, ls=(0, (4, 2)))
    avg = lambda code: f'{cells(code).mean() + 0.0:+.1f} %'.replace('+0.0', '0.0').replace('-0.0', '0.0').replace('-', '−')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=TG[tr][0], alpha=0.5, edgecolor=TG[tr][0], label=f'trained: average {avg(tr)}'),
                       plt.Line2D([], [], color=INK2, lw=1.5, ls=(0, (4, 2)), label=f'random direction: average {avg(ct)}')],
              fontsize=9.5, loc='upper right', handlelength=1.6, borderaxespad=0.2, frameon=True, facecolor='white',
              edgecolor='none', framealpha=1.0)
    ax.axvline(0, color=INK2, lw=0.6, zorder=0)
    ax.set_xlim(-32, 52)
    ax.set_ylim(0, top * 1.36)      # room for the legend above the tallest bar
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, integer=True))
    ax.set_xlabel('change of spacing (% of the module spacing)')
    ax.set_ylabel('share of cells (%)')
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title('small steps' if tr == 'lgrid' else 'large steps', fontsize=11, color=INK, loc='left')
  save(fig, 'spacing_change', PAGE)


def fig_page_scores(S):
  """Left: score over training. Right: the score of every agent at the end; a line joins the two agents of a step
  size that started from the same cells (random direction and trained)."""
  T = S.get('lattice') or {}
  marks = sorted(T.get('scores', {}).get('open', {}), key=int)
  traj = lattice_traj()
  if not marks or not traj:
    return
  mark = marks[-1]
  sc = T['scores']['open'][mark]
  codes = [c for c in TG_ORDER if c in traj]
  xmax = max(t[-1][0] for v in traj.values() for t in v.values())
  fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw=dict(wspace=0.2, width_ratios=[1.0, 1.0]))
  score_curves(axes[0], codes, xmax, frame_ticks(xmax), ylim=100)
  axes[0].set_title('score during training', fontsize=11, color=INK, loc='left')
  ax = axes[1]
  cols = {c: colr for c, colr, _ in TG_FIXED}
  cols.update({c: TG[c][0] for c in TG})
  pos = dict(gc100=0.0, lgridX=1.5, lgrid=2.7, lgrid3X=4.3, lgrid3=5.5, gcvar=7.1, gcvar3=8.3)
  names = dict(gc100='regular\ngrid', lgridX='random', lgrid='trained', lgrid3X='random', lgrid3='trained',
               gcvar='fixed\nspread', gcvar3='fixed\nspread\n× 3')
  seeds_of = lambda c: (sc['codes'][c] if c in sc['codes'] else sc['fixed'][c])['seeds']
  for tr, ct in (('lgrid', 'lgridX'), ('lgrid3', 'lgrid3X')):
    if tr in sc['codes'] and ct in sc['codes']:
      for k in sorted(set(seeds_of(tr)) & set(seeds_of(ct))):
        ax.plot([pos[ct], pos[tr]], [seeds_of(ct)[k], seeds_of(tr)[k]], color=GREY, lw=0.7, alpha=0.7, zorder=1)
  for c, x0 in pos.items():
    if c not in sc['codes'] and c not in sc.get('fixed', {}):
      continue
    v = list(seeds_of(c).values())
    control = c.endswith('X')
    ax.scatter(np.full(len(v), x0), v, s=26, facecolors='white' if control else cols[c], edgecolors=cols[c], linewidths=1.3,
               zorder=3)
    ax.plot([x0 - 0.4, x0 + 0.4], [np.mean(v)] * 2, color=cols[c], lw=2.6, solid_capstyle='butt', zorder=2)
  ax.set_xticks(list(pos.values()))
  ax.set_xticklabels([names[c] for c in pos], fontsize=9.5, linespacing=0.95)
  for (a, b), label in (((pos['lgridX'], pos['lgrid']), 'small steps'), ((pos['lgrid3X'], pos['lgrid3']), 'large steps')):
    ax.annotate('', xy=(a - 0.45, -0.105), xytext=(b + 0.45, -0.105), xycoords=('data', 'axes fraction'),
                textcoords=('data', 'axes fraction'), arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8), annotation_clip=False)
    ax.text((a + b) / 2, -0.12, label, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=9.5, color=INK)
  ax.set_xlim(-0.75, 9.05)
  ax.set_ylim(0, 100)
  ax.set_ylabel(f'score after {mark} million frames')
  ax.grid(axis='y', color=GRID, lw=0.6)
  ax.set_axisbelow(True)
  ax.set_title('every agent at the end', fontsize=11, color=INK, loc='left')
  save(fig, 'scores', PAGE)


# ------------------------------------------------------- 8. LSTM agents
def fig_lstm(S):
  rows = read_csv('curves.csv')
  cols = dict(gc100=BLUE, u20=ORANGE, prop10=TEAL, mec=VIOLET, gcvar3='#082a57', mecreal='#9a3412')
  labels = dict(gc100='grid only', u20='20 cm', prop10='10 % of spacing', mec='Ouchi & Fujisawa',
                gcvar3='spread × 3', mecreal='Ouchi & Fujisawa + all three')
  codes = ['gc100', 'u20', 'prop10', 'mec']
  last = S['lstm'].get(str(max(S['lstm_marks'])), {}).get('codes', {})
  codes += [c for c in ('gcvar3', 'mecreal') if last.get(c, {}).get('n', 0) >= 8]      # follow-on block lx, once complete
  data = curves_by(rows, 'mix', 'lstm', codes)
  if not data:
    print('no LSTM curves yet')
    return
  codes = [c for c in codes if c in data]
  fig = plt.figure(figsize=(9.6 + 0.6 * max(0, len(codes) - 4), 3.6))
  gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0 + 0.2 * max(0, len(codes) - 4)], wspace=0.42)
  ax = fig.add_subplot(gs[0])
  xmax = max(max(d) for v in data.values() for d in v.values())
  ymax = max(max(d.values()) for v in data.values() for d in v.values())
  ax.set_xlim(0, xmax)
  ax.set_ylim(0, ymax * 0.95)
  draw_curves(ax, data, codes, cols, labels)
  ax.set_xlabel('training frames (million)')
  ax.set_ylabel('score in the mix of changed rooms')
  handles = [plt.Line2D([], [], color=cols[c], lw=2.0, label=labels[c]) for c in codes if c in data]
  ax.legend(handles=handles, fontsize=9, loc='lower right', handlelength=1.4)
  ax = fig.add_subplot(gs[1])
  marks = sorted([k for k in S['lstm'] if k.isdigit()], key=int)
  if marks:
    blk = S['lstm'][marks[-1]]
    cs = [c for c in codes if c in blk['codes']]
    for i, c in enumerate(cs):
      g = blk['codes'][c]
      v = np.array(list(g['seeds'].values()))
      ax.scatter(np.full(len(v), i) + np.linspace(-0.16, 0.16, len(v)), v, s=15, color=cols[c], alpha=0.6, lw=0)
      ax.plot([i - 0.27, i + 0.27], [g['mean']] * 2, color=cols[c], lw=2.6, solid_capstyle='round')
    ax.set_xticks(range(len(cs)))
    ax.set_xticklabels([SHORT[c] for c in cs], fontsize=9.5)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.6, len(cs) - 0.4)
    ax.set_ylabel(f'score at {marks[-1]} M frames')
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
  save(fig, 'lstm_rooms')


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--only', default='codes,recorded,rooms,inputs,open,door,lattice,curves,learned,trained,page,lstm')
  ap.add_argument('--open_mark', type=int, default=None)
  ap.add_argument('--screen_mark', type=int, default=None)
  ap.add_argument('--dir', default=None, help='read summary.json and data/ from here and write figures/ here '
                  '(for a copy of the data, the figures of the trainable-grid page go to <dir>/trainable_grid/figures)')
  args = ap.parse_args()
  if args.dir:
    global OUT, PAGE
    OUT = os.path.abspath(args.dir)
    if OUT != os.path.abspath(os.path.join(ROOT, 'results', 'code_variations')):
      PAGE = os.path.join(OUT, 'trainable_grid')      # a copy of the data gets its own copy of that page's figures
  only = set(args.only.split(','))
  if 'codes' in only:
    fig_codes()
  if 'recorded' in only:
    fig_recorded()
  if 'rooms' in only:
    fig_rooms()
  if 'inputs' in only:
    fig_inputs()
  if not os.path.exists(os.path.join(OUT, 'summary.json')):
    return
  S = summary()
  top = args.open_mark or max(S['marks'])
  low = args.screen_mark or min(S['marks'])
  if 'open' in only:
    fig_scores(S, 'open', top, ['gc100', 'u20', 'prop10', 'prop27', 'gard', 'mec', 'rand', 'side'], 'open_shifts')
  if 'lattice' in only:
    fig_scores(S, 'open', low, ['gc100', 'gcvar', 'gcvar3', 'gcshear', 'gcjit', 'mec', 'mecreal', 'm1', 'm1var'],
               'open_lattice', ref='gc100')
    fig_scores(S, 'open', low, ['gc100', 'u20', 'two', 'lr30', 'p100'], 'open_more_shifts')
    if 'gcvar3' in S['open'].get(str(top), {}).get('codes', {}):      # the screen codes continued (block ox)
      fig_scores(S, 'open', top, ['gc100', 'gcvar', 'gcvar3', 'gcshear', 'gcjit', 'mec', 'mecreal', 'm1', 'm1var'],
                 'open_lattice_600', ref='gc100')
  if 'door' in only:
    dx = [c for c in ('gcvar3', 'mecreal')       # follow-on block dx, once complete
          if S['door'].get(str(top), {}).get('codes', {}).get(c, {}).get('n', 0) >= 8]
    fig_scores(S, 'door', top, ['none', 'gc100', 'u20', 'prop10', 'gard', 'mec', 'rand'] + dx, 'door_shifts')
  if 'curves' in only:
    fig_curves(S)
    fig_spread_curves(S)
  if 'learned' in only:
    fig_learned(S)
  if 'trained' in only:
    fig_trained_lattice(S)
    fig_trained_cells(S)
  if 'page' in only:      # the page results/trainable_grid
    fig_page_idea()
    fig_page_spread(S)
    fig_page_cells()
    fig_page_scores(S)
  if 'lstm' in only:
    fig_lstm(S)


if __name__ == '__main__':
  main()
