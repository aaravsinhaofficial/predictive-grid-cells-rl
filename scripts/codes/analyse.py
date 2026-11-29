"""Analysis of the code-variation experiment (plan: results/code_variations/PLAN.md).

Reads the collected run directories runs_codes/<block>/<run>/ (episodes.csv,
metrics.jsonl, train.log, config.json, eval/*.json) and writes

  results/code_variations/summary.json     every number used in the write-up
  results/code_variations/RESULTS.md       all tables
  results/code_variations/data/*.csv       scores per run, learning curves, final tests, learned look-aheads

Outcome (fixed in the plan): the training score, i.e. the mean reward per
episode over the last 25 M frames before a mark (300 M and 600 M frames; the
last 50 M before 250 M and 500 M for the LSTM agents). Comparisons are paired
within seed: paired t-test, 95 % confidence interval, exact sign-flip p, and
Holm correction inside each list of named comparisons.

  python -m scripts.codes.analyse                # all blocks
  python -m scripts.codes.analyse --marks 20,40  # early look while the runs are going (not the planned marks)
"""
import argparse
import csv
import glob
import itertools
import json
import os
import re
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from scripts.codes.matrix import (DOOR_CORE, LABEL, LSTM_CODES, FOLLOW_CODES, OPEN_CORE, OPEN_SCREEN,  # noqa: E402
                                  TRAINED_GRID)
LSTM_CODES = tuple(LSTM_CODES) + tuple(FOLLOW_CODES)

BASE = os.path.join(ROOT, 'runs_codes')
OUT = os.path.join(ROOT, 'results', 'code_variations')
BLOCKS = ('oc', 'os', 'dr', 'tr', 'lstm', 'trl', 'free', 'ox', 'dx', 'lx', 'tg')   # a later block continues runs of an earlier one
M = 1_000_000
SPACINGS_CM = [40.0, 56.8, 80.656, 114.53]


# ------------------------------------------------------------------ reading
def read_episodes(run_dir):
  """(frames, reward) of every logged episode, in training order. Episodes
  logged after a saved state and before an interruption are logged again when
  the run resumes from that state; the first copy is dropped."""
  path = os.path.join(run_dir, 'episodes.csv')
  fr, ret = [], []
  if not os.path.exists(path):
    return np.zeros(0, np.int64), np.zeros(0)
  resumes = []
  log = os.path.join(run_dir, 'train.log')
  if os.path.exists(log):
    with open(log, errors='replace') as f:
      resumes = [int(x) for x in re.findall(r'resumed at frames=(\d+)', f.read())]
  with open(path, errors='replace') as f:
    next(f, None)
    for line in f:
      p = line.split(',')
      try:
        a, b = int(p[0]), float(p[3])
      except (ValueError, IndexError):
        continue          # a line cut off by an interruption
      if fr and a < fr[-1]:
        # the run went back to a saved state: drop what was logged after it
        start = max([r for r in resumes if r <= a] or [a - 12800])
        while fr and fr[-1] > start:
          fr.pop()
          ret.pop()
      fr.append(a)
      ret.append(b)
  return np.asarray(fr, np.int64), np.asarray(ret, float)


def window(fr, ret, lo, hi):
  m = (fr > lo) & (fr <= hi)
  return (float(ret[m].mean()), int(m.sum())) if m.any() else (float('nan'), 0)


def read_metrics(run_dir, keys):
  out = []
  path = os.path.join(run_dir, 'metrics.jsonl')
  if not os.path.exists(path):
    return out
  with open(path, errors='replace') as f:
    for line in f:
      try:
        j = json.loads(line)
      except ValueError:
        continue
      if all(k in j for k in keys):
        while out and out[-1][0] >= j['frames']:      # the run went back to a saved state
          out.pop()
        out.append([j['frames']] + [j[k] for k in keys])
  return out


def read_evals(run_dir):
  ev = {}
  for f in glob.glob(os.path.join(run_dir, 'eval', '*.json')):
    name = os.path.basename(f)[:-5]
    if '@' in name:
      continue
    try:
      j = json.load(open(f))
      ev[name] = dict(score=j['mean_score'], frames=j.get('frames'), path_eff=j.get('mean_path_eff'),
                      first_goal=j.get('mean_first_goal_step'), post_rate=j.get('post_discovery_goal_rate'))
    except Exception:
      pass
  return ev


def load(blocks, base=BASE):
  runs = {}
  for tag in blocks:
    for cfg_path in sorted(glob.glob(os.path.join(base, tag, '*', 'config.json'))):
      d = os.path.dirname(cfg_path)
      name = os.path.basename(d)
      m = re.match(r'^(?P<code>[A-Za-z0-9]+)_(?P<env>open|door|mix)_(?P<arm>ffb|lstm)_s(?P<seed>\d+)$', name)
      if not m:
        continue
      try:
        cfg = json.load(open(cfg_path))
      except ValueError:
        continue
      fr, ret = read_episodes(d)
      budget = int(cfg.get('frames', 0))
      # A final test counts only if it was run on the network trained for the whole budget. (A continued
      # run starts from a copy of its first block, which still holds the tests of the first budget.)
      evals = {k: v for k, v in read_evals(d).items() if v['frames'] is None or v['frames'] >= budget - 1.5 * M}
      rec = dict(name=name, tag=tag, dir=d, code=m['code'], env=m['env'], arm=m['arm'],
                 seed=int(m['seed']), budget=budget, fr=fr, ret=ret,
                 frames_done=int(fr.max()) if len(fr) else 0, evals=evals,
                 # 1, 2: trainable look-aheads (per cell, per module); 3: trainable spacing and orientation
                 learn=int(cfg.get('learn_shift') or 0) or (3 if cfg.get('learn_lattice') else 0))
      rec['evals_at'] = {rec['budget'] // M: rec['evals']}      # final tests by training budget (M frames)
      old = runs.get(name)
      if old is not None and old['budget'] < rec['budget']:
        # The same run continued in a later block. Its history up to the first budget is kept exactly
        # as the first block recorded it, so the readout at the first budget cannot change.
        if not len(fr) or fr.max() <= old['budget']:
          rec.update(fr=old['fr'], ret=old['ret'], frames_done=old['frames_done'])
        else:
          keep, more = old['fr'] <= old['budget'], fr > old['budget']
          rec.update(fr=np.concatenate([old['fr'][keep], fr[more]]), ret=np.concatenate([old['ret'][keep], ret[more]]))
          rec['frames_done'] = int(rec['fr'].max())
        rec['evals_at'] = {**old['evals_at'], **({rec['budget'] // M: rec['evals']} if rec['evals'] else {})}
        rec['first_tag'] = old['tag']
      elif old is not None:
        continue
      runs[name] = rec
  return runs


# -------------------------------------------------------------------- stats
def flip_p(d):
  d = np.asarray(d, float)
  if len(d) < 2 or len(d) > 16:
    return None
  signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
  return float((np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def one_sample(d):
  d = np.asarray([x for x in d if x == x], float)
  n = len(d)
  if n < 2:
    return dict(n=n, diff=float(d.mean()) if n else None, sem=None, ci95=None, p=None, p_flip=None,
                pos=int((d > 0).sum()), seeds=[float(x) for x in d])
  sd = d.std(ddof=1)
  return dict(n=n, diff=float(d.mean()), sem=float(sd / np.sqrt(n)), sd=float(sd),
              ci95=float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)),
              p=float(stats.ttest_1samp(d, 0.0).pvalue) if sd > 0 else None, p_flip=flip_p(d),
              pos=int((d > 0).sum()), seeds=[float(x) for x in d])


def paired(sa, sb):
  """sa, sb: {seed: score}. Statistics of a - b over the seeds both have."""
  seeds = sorted(set(sa) & set(sb))
  seeds = [s for s in seeds if sa[s] == sa[s] and sb[s] == sb[s]]
  st = one_sample([sa[s] - sb[s] for s in seeds])
  st.update(a=float(np.mean([sa[s] for s in seeds])) if seeds else None,
            b=float(np.mean([sb[s] for s in seeds])) if seeds else None, seed_ids=seeds)
  return st


def holm(tests):
  """Adds p_holm to a list of statistics (those with a p value)."""
  idx = [i for i, t in enumerate(tests) if t.get('p') is not None]
  order = sorted(idx, key=lambda i: tests[i]['p'])
  m, running = len(order), 0.0
  for rank, i in enumerate(order):
    running = max(running, min(1.0, (m - rank) * tests[i]['p']))
    tests[i]['p_holm'] = running
  return tests


def group_mean(sc):
  v = [x for x in sc.values() if x == x]
  n = len(v)
  return dict(n=n, mean=float(np.mean(v)) if n else None,
              sem=float(np.std(v, ddof=1) / np.sqrt(n)) if n > 1 else None,
              seeds={int(k): float(x) for k, x in sc.items()})


# ----------------------------------------------------------------- analysis
def scores_at(runs, env, arm, mark, win):
  """{code: {seed: training score}} of the runs that reached the mark."""
  out = {}
  for r in runs.values():
    if r['env'] != env or r['arm'] != arm or r['learn']:
      continue
    if r['frames_done'] < mark * M - 1.5 * M or r['budget'] < mark * M - M:
      continue
    s, n = window(r['fr'], r['ret'], (mark - win) * M, mark * M)
    if n:
      out.setdefault(r['code'], {})[r['seed']] = s
  return out


def final_tests(runs, env, arm, budget_m):
  """{code: {seed: {probe: score}}} for finished runs of that budget."""
  out = {}
  for r in runs.values():
    ev = r['evals_at'].get(budget_m)
    if r['env'] != env or r['arm'] != arm or r['learn'] or not ev or 'intact' not in ev:
      continue
    out.setdefault(r['code'], {})[r['seed']] = {k: v['score'] for k, v in ev.items()}
  return out


def search_and_return(runs, env, arm, budget_m):
  """{code: {first_goal, returns, returns_no_goal}} from the final tests: the step of the first goal of an
  episode (the search) and the goals per 1000 steps after it (the returns), with the goal code on and off."""
  got = {}
  for r in runs.values():
    ev = r['evals_at'].get(budget_m)
    if r['env'] != env or r['arm'] != arm or r['learn'] or not ev or 'intact' not in ev:
      continue
    g = got.setdefault(r['code'], dict(first_goal={}, returns={}, returns_no_goal={}))
    if ev['intact'].get('first_goal') is not None:
      g['first_goal'][r['seed']] = ev['intact']['first_goal']
    if ev['intact'].get('post_rate') is not None:
      g['returns'][r['seed']] = ev['intact']['post_rate']
    if ev.get('no_goal', {}).get('post_rate') is not None:
      g['returns_no_goal'][r['seed']] = ev['no_goal']['post_rate']
  return {c: {k: group_mean(v) for k, v in g.items() if v} for c, g in got.items()}


def contrast_block(sc, named, descriptive, ref_all=('u20', 'gc100')):
  res = dict(codes={c: group_mean(v) for c, v in sc.items()}, named=[], descriptive=[], vs={})
  for a, b in named:
    if a in sc and b in sc:
      res['named'].append(dict(paired(sc[a], sc[b]), name=f'{a} - {b}', a_code=a, b_code=b))
  holm(res['named'])
  for a, b in descriptive:
    if a in sc and b in sc:
      res['descriptive'].append(dict(paired(sc[a], sc[b]), name=f'{a} - {b}', a_code=a, b_code=b))
  for ref in ref_all:
    if ref in sc:
      res['vs'][ref] = {c: paired(sc[c], sc[ref]) for c in sc if c != ref}
  return res


def many_vs_one(sc):
  pairs = [('rand', 'u20'), ('mec', 'prop27'), ('gard', 'prop10')]
  if not all(a in sc and b in sc for a, b in pairs):
    return None
  seeds = sorted(set.intersection(*[set(sc[c]) for p in pairs for c in p]))
  d = [np.mean([sc[a][s] - sc[b][s] for a, b in pairs]) for s in seeds]
  return dict(one_sample(d), name='many distances - one distance (mean of three matched pairs)', seed_ids=seeds)


# Codes with 169 predictive cells (the lesion of the predictive cells is count-matched to the
# random lesions only for these) and codes with any look-ahead at all.
PGC169 = ('u20', 'prop10', 'prop27', 'mec', 'gard', 'rand', 'two', 'side', 'lr30', 'mecreal')
SHIFTED = PGC169 + ('p100',)


def lesions(ft):
  """Costs of switching cells off at test time, per code: mean over seeds."""
  out = {}
  for code, by_seed in ft.items():
    rows = dict(pgc_specific=[], pgc_as_gc=[], no_code=[], no_goal=[], intact=[])
    for s, ev in by_seed.items():
      if 'intact' not in ev:
        continue
      rows['intact'].append(ev['intact'])
      sham = [ev[k] for k in ('sham0', 'sham1', 'sham2') if k in ev]
      if 'no_pgc' in ev and sham and code in PGC169:
        rows['pgc_specific'].append(float(np.mean(sham)) - ev['no_pgc'])
      for k in ('pgc_as_gc', 'no_code', 'no_goal'):
        if k in ev and (k != 'pgc_as_gc' or code in SHIFTED) and code != 'none':
          rows[k].append(ev['intact'] - ev[k])
    out[code] = {k: one_sample(v) for k, v in rows.items() if v}
  return out


def learned(runs):
  """Trainable look-aheads: trajectory and end value per run, cm per module."""
  keys = [f'shift_fwd_m{m}' for m in range(4)]
  out = {}
  for r in runs.values():
    if r['learn'] != 2:
      continue
    rows = read_metrics(r['dir'], keys)
    if not rows:
      continue
    a = np.asarray(rows, float)
    last = a[a[:, 0] >= a[-1, 0] - 25 * M]
    out[r['name']] = dict(code=r['code'], env=r['env'], seed=r['seed'], frames=float(a[-1, 0]),
                          end_cm=[float(x) for x in last[:, 1:].mean(0)],
                          traj=[[float(x) for x in row] for row in a[::max(1, len(a) // 150)]])
  groups = {}
  for v in out.values():
    groups.setdefault(f'{v["code"]}_{v["env"]}', []).append(v['end_cm'])
  summ = {}
  for k, v in groups.items():
    v = np.asarray(v)
    summ[k] = dict(n=len(v), mean_cm=[float(x) for x in v.mean(0)],
                   sem_cm=[float(x) for x in (v.std(0, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.full(4, np.nan))],
                   frac=[float(x) for x in v.mean(0) / np.asarray(SPACINGS_CM)],
                   per_seed=[[float(x) for x in row] for row in v])
  return dict(runs=out, groups=summ)


LAT_KEYS = (['lat_s_sd', 'lat_o_sd'] + [f'lat_s_sd_m{m}' for m in range(4)] + [f'lat_o_sd_m{m}' for m in range(4)]
            + [f'lat_s_mean_m{m}' for m in range(4)] + [f'lat_o_mean_m{m}' for m in range(4)] + ['lat_s_clamped'])
LAT_REF = ('gc100', 'gcvar', 'gcvar3')      # fixed codes the trainable code is set against
# Spread of the fixed codes in the same units (SD of spacing in %, SD of orientation in degrees).
LAT_FIXED_SPREAD = dict(gc100=(0.0, 0.0), gcvar=(6.0, 1.0), gcvar3=(18.0, 3.0))
# The control redraws its signs at every update. Real gradient noise lasts about one episode (14 updates), so
# noise alone gives a trained run about this much more variance than the control (measured on frozen networks,
# PLAN.md, "Added after the launch of block tg"). Spread "beyond chance" is computed against it.
LAT_NOISE_VAR = 1.3
LAT_RISE_M = 100      # "still rising": the part beyond the control at the mark against this many million frames earlier


def beyond_chance(t_s, c_s, t_o, c_o):
  """Spread of a trained run beyond its noise control, from the SDs of the two (spacing in %, orientation in
  degrees; each the mean of the four module SDs): sqrt(trained^2 - 1.3 x control^2), 0 where that is negative.
  Third value: the balance of the two, spacing (as a fraction) over orientation (radians); None unless both are
  above zero. 1 = the same in both, as chance gives; a recorded module has 6 % and 1 degree, which is 3.4."""
  es = t_s ** 2 - LAT_NOISE_VAR * c_s ** 2
  eo = t_o ** 2 - LAT_NOISE_VAR * c_o ** 2
  bal = float(np.sqrt(es) / (np.radians(np.sqrt(eo)) * 100.0)) if es > 0 and eo > 0 else None
  return float(np.sqrt(max(es, 0.0))), float(np.sqrt(max(eo, 0.0))), bal


def both(s_sd_percent, o_sd_deg):
  """Spacing and orientation spread as one number: the SD of the displacement of a firing field that lies
  1 m from the centre of the room, in cm (a 1 % spacing change and a 0.01 rad turn both move it by 1 cm)."""
  return float(np.hypot(s_sd_percent, np.radians(o_sd_deg) * 100.0))


def learned_lattice(runs, marks):
  """Trainable spacing and orientation (block tg): the spread within a module that each run has reached
  (SD of the spacing in % of the module spacing, SD of the orientation in degrees, mean over the four
  modules), the module means, and the scores against the noise control and the fixed codes."""
  out, per, per_before = {}, {}, {}
  for r in runs.values():
    if r['learn'] != 3:
      continue
    rows = read_metrics(r['dir'], LAT_KEYS)
    if not rows:
      continue
    a = np.asarray(rows, float)
    rec = dict(code=r['code'], env=r['env'], seed=r['seed'], frames=float(a[-1, 0]), at={},
               traj=[[float(x) for x in row[:3]] for row in a[::max(1, len(a) // 150)]] + [[float(x) for x in a[-1, :3]]])
    for mark in marks:
      if a[-1, 0] >= mark * M - 1.5 * M:
        row = a[a[:, 0] <= mark * M + 0.5 * M][-1]            # the values at the mark
        at = {k: float(v) for k, v in zip(LAT_KEYS, row[1:])}
        at['both'] = both(at['lat_s_sd'], at['lat_o_sd'])
        rec['at'][str(mark)] = at
        g = per.setdefault((r['env'], str(mark)), {}).setdefault(r['code'], {})
        for k, v in at.items():
          g.setdefault(k, {})[r['seed']] = v
        earlier = a[a[:, 0] <= (mark - LAT_RISE_M) * M + 0.5 * M]      # the same LAT_RISE_M million frames earlier
        if mark > LAT_RISE_M and len(earlier):
          g = per_before.setdefault((r['env'], str(mark)), {}).setdefault(r['code'], {})
          for k, v in zip(LAT_KEYS[:2], earlier[-1][1:3]):
            g.setdefault(k, {})[r['seed']] = float(v)
    out[r['name']] = rec
  res = dict(runs=out, spread={}, scores={}, final_test={}, pairs=[list(p) for p in TRAINED_GRID],
             fixed_spread={c: dict(s=v[0], o=v[1], both=both(*v)) for c, v in LAT_FIXED_SPREAD.items()})
  for (env, mark), codes in per.items():
    blk = dict(codes={c: {k: group_mean(v) for k, v in ks.items()} for c, ks in codes.items()}, pairs={})
    for tr, ct, _ in TRAINED_GRID:      # trained against its noise control, paired within seed
      if tr in codes and ct in codes:
        d = {k: paired(codes[tr][k], codes[ct][k]) for k in ('lat_s_sd', 'lat_o_sd', 'both')}
        seeds = sorted(set(codes[tr]['lat_s_sd']) & set(codes[ct]['lat_s_sd']))
        for k in ('lat_s_sd', 'lat_o_sd'):      # how many times the spread of the control
          d[k + '_ratio'] = group_mean({s_: codes[tr][k][s_] / codes[ct][k][s_] for s_ in seeds if codes[ct][k][s_] > 0})
        # spread beyond chance: sqrt(trained^2 - 1.3 x control^2) (0 where that is negative), and its balance:
        # spacing (as a fraction) over orientation (radians). 1 = the same in both, as chance gives; a recorded
        # module has 6 % and 1 degree, which is 3.4.
        ex, bs, bo = {}, {}, {}
        for s_ in seeds:
          bs[s_], bo[s_], bal = beyond_chance(codes[tr]['lat_s_sd'][s_], codes[ct]['lat_s_sd'][s_],
                                              codes[tr]['lat_o_sd'][s_], codes[ct]['lat_o_sd'][s_])
          if bal is not None:
            ex[s_] = bal
        d['beyond_s'], d['beyond_o'] = group_mean(bs), group_mean(bo)
        d['excess_spacing_over_orientation'] = group_mean(ex)
        # is the part beyond the control still rising? The same quantity LAT_RISE_M million frames earlier, and the
        # change since then, paired within seed. (The raw spread of every arm rises for ever: noise grows as sqrt(t).)
        eb = per_before.get((env, mark), {})
        if tr in eb and ct in eb:
          b0s, b0o = {}, {}
          for s_ in seeds:
            if all(s_ in eb[c_][k] for c_ in (tr, ct) for k in ('lat_s_sd', 'lat_o_sd')):
              b0s[s_], b0o[s_], _ = beyond_chance(eb[tr]['lat_s_sd'][s_], eb[ct]['lat_s_sd'][s_],
                                                  eb[tr]['lat_o_sd'][s_], eb[ct]['lat_o_sd'][s_])
          if b0s:
            d['before'] = dict(mark=int(mark) - LAT_RISE_M, beyond_s=group_mean(b0s), beyond_o=group_mean(b0o))
            d['rise_s'], d['rise_o'] = paired(bs, b0s), paired(bo, b0o)
        blk['pairs'][tr] = d
    # three times the steps, three times the spread? Large steps over small steps, per seed: the raw spread of the
    # controls and of the trained arms, and the part of the trained arms beyond chance
    (small, small_ct, _), (big, big_ct, _) = TRAINED_GRID
    ratio = lambda xa, xb: group_mean({s_: xa[s_] / xb[s_] for s_ in sorted(set(xa) & set(xb)) if xb[s_] > 0})
    blk['steps3'] = {}
    for kind, hi, lo in (('trained', big, small), ('control', big_ct, small_ct)):
      if hi in codes and lo in codes:
        blk['steps3'][kind] = {k: ratio(codes[hi][k], codes[lo][k]) for k in ('lat_s_sd', 'lat_o_sd')}
    if big in blk['pairs'] and small in blk['pairs']:
      for k in ('beyond_s', 'beyond_o'):
        blk['steps3']['trained'][k] = ratio(blk['pairs'][big][k]['seeds'], blk['pairs'][small][k]['seeds'])
    # module means: the spacing change of a module counts only if it has the same sign across the agents (noise
    # is shared between the cells of a module, so the control's range is no yardstick); module orientations
    # differ by seed, so the orientation change of a module is reported as a size only
    blk['module_means'] = {}
    for c_, ks in codes.items():
      blk['module_means'][c_] = dict(
          s=[one_sample(list(ks[f'lat_s_mean_m{m}'].values())) for m in range(4)],
          o_abs=[group_mean({k_: abs(v_) for k_, v_ in ks[f'lat_o_mean_m{m}'].items()}) for m in range(4)],
          s_abs=[group_mean({k_: abs(v_) for k_, v_ in ks[f'lat_s_mean_m{m}'].items()}) for m in range(4)])
    res['spread'].setdefault(env, {})[mark] = blk
  for env in sorted({r['env'] for r in runs.values() if r['learn'] == 3}):
    for mark in marks:
      sc = {}
      for r in runs.values():
        if r['learn'] == 3 and r['env'] == env and r['frames_done'] >= mark * M - 1.5 * M:
          v, n = window(r['fr'], r['ret'], (mark - 25) * M, mark * M)
          if n:
            sc.setdefault(r['code'], {})[r['seed']] = v
      if not sc:
        continue
      fixed = scores_at(runs, env, 'ffb', mark, 25)
      blk = dict(codes={c: group_mean(v) for c, v in sc.items()},
                 vs={ref: {c: paired(sc[c], fixed[ref]) for c in sc} for ref in LAT_REF if ref in fixed},
                 fixed={ref: group_mean(fixed[ref]) for ref in LAT_REF if ref in fixed}, pairs={}, cross={})
      for tr, ct, _ in TRAINED_GRID:
        if tr in sc and ct in sc:
          blk['pairs'][tr] = paired(sc[tr], sc[ct])
      for a_, b_ in (('lgrid3', 'lgrid'), ('lgrid3X', 'lgridX'), ('lgrid', 'lgrid3X')):
        if a_ in sc and b_ in sc:
          blk['cross'][f'{a_} - {b_}'] = paired(sc[a_], sc[b_])
      res['scores'].setdefault(env, {})[str(mark)] = blk
    # final 200-episode tests of the finished runs (goal code on and off)
    ft = {}
    for r in runs.values():
      ev = r['evals_at'].get(r['budget'] // M)
      if r['learn'] == 3 and r['env'] == env and ev and 'intact' in ev:
        g = ft.setdefault(r['code'], {})
        for probe, v in ev.items():
          g.setdefault(probe, {})[r['seed']] = v['score']
        if ev['intact'].get('first_goal') is not None:
          g.setdefault('first_goal', {})[r['seed']] = ev['intact']['first_goal']
        if ev['intact'].get('post_rate') is not None:
          g.setdefault('returns', {})[r['seed']] = ev['intact']['post_rate']
    if ft:
      res['final_test'][env] = {c: {k: group_mean(v) for k, v in g.items()} for c, g in ft.items()}
  return res


COURSE_STEP_M = 100      # block tg as it unfolded: read off every this many million frames


def lattice_course(runs, top, env='open'):
  """Block tg as it unfolded: every COURSE_STEP_M million frames up to the last mark, the training score (last
  25 M frames before the point) of the four arms and of the fixed codes they are set against, and the spread
  within a module that the arms had reached. A description of the runs: the plan reads the last mark only."""
  marks = list(range(COURSE_STEP_M, int(top) + 1, COURSE_STEP_M))
  arms = [c for pair in TRAINED_GRID for c in pair[:2]]
  sc, sp = {}, {}
  for r in runs.values():
    if r['env'] != env or r['arm'] != 'ffb' or not (r['code'] in LAT_REF and not r['learn'] or r['code'] in arms and r['learn'] == 3):
      continue
    rows = np.asarray(read_metrics(r['dir'], LAT_KEYS[:2]), float) if r['learn'] == 3 else np.zeros((0, 3))
    for mark in marks:
      if r['frames_done'] < mark * M - 1.5 * M:
        continue
      v, n = window(r['fr'], r['ret'], (mark - 25) * M, mark * M)
      if n:
        sc.setdefault(r['code'], {}).setdefault(str(mark), {})[r['seed']] = v
      if len(rows) and rows[-1, 0] >= mark * M - 1.5 * M:
        row = rows[rows[:, 0] <= mark * M + 0.5 * M][-1]      # the values at the mark, as in learned_lattice()
        for k, x in zip(LAT_KEYS[:2], row[1:3]):
          sp.setdefault(r['code'], {}).setdefault(str(mark), {}).setdefault(k, {})[r['seed']] = float(x)
  if not any(c in sc for c in arms):
    return {}
  return dict(marks=marks,
              scores={c: {m: group_mean(v) for m, v in by.items()} for c, by in sc.items()},
              spread={c: {m: {k: group_mean(v) for k, v in ks.items()} for m, ks in by.items()} for c, by in sp.items()})


def old_reference(mark):
  """Training score of the earlier gc100 / u20 code-only runs (same seeds, same
  code path) at a mark: the check that a rerun reproduces a run."""
  out = {}
  for code, old in (('gc100', 'gc100'), ('u20', 'pgc33')):
    for seed in range(1, 9):
      for base in ('runs_ext', 'runs'):
        d = os.path.join(ROOT, base, f'{old}_ffb_s{seed}')
        if os.path.exists(os.path.join(d, 'episodes.csv')):
          fr, ret = read_episodes(d)
          if len(fr) and fr.max() >= mark * M - 1.5 * M:
            s, n = window(fr, ret, (mark - 25) * M, mark * M)
            if n:
              out.setdefault(code, {})[seed] = s
              break
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--blocks', default=','.join(BLOCKS))
  ap.add_argument('--marks', default='300,600', help='frame marks (M) for the code-only agents')
  ap.add_argument('--lstm_marks', default='250,500')
  ap.add_argument('--out', default=OUT)
  ap.add_argument('--base', default=BASE)
  args = ap.parse_args()
  marks = [int(x) for x in args.marks.split(',')]
  lstm_marks = [int(x) for x in args.lstm_marks.split(',')]
  runs = load(args.blocks.split(','), args.base)
  os.makedirs(os.path.join(args.out, 'data'), exist_ok=True)
  S = dict(marks=marks, lstm_marks=lstm_marks, labels=LABEL, n_runs=len(runs),
           progress={t: dict(n=sum(r['tag'] == t for r in runs.values()),
                             frames_min=min([r['frames_done'] for r in runs.values() if r['tag'] == t] or [0]) / M,
                             frames_max=max([r['frames_done'] for r in runs.values() if r['tag'] == t] or [0]) / M,
                             evaluated=sum(r['tag'] == t and 'intact' in r['evals'] for r in runs.values()))
                     for t in args.blocks.split(',')},
           open={}, door={}, lstm={})

  top = max(marks)
  for mark in marks:
    # ----- open room
    sc = scores_at(runs, 'open', 'ffb', mark, 25)
    if sc:
      if mark == top:
        named = [('prop10', 'u20'), ('mec', 'u20'), ('gard', 'u20'), ('side', 'u20')]
        desc = [('prop27', 'u20'), ('prop27', 'rand'), ('rand', 'u20'), ('mec', 'prop27'), ('gard', 'prop10'),
                ('u20', 'gc100'),
                # the screen codes, once continued to this mark (block ox; not in the plan)
                ('gcvar', 'gc100'), ('gcvar3', 'gc100'), ('gcvar3', 'gcvar'), ('gcshear', 'gc100'), ('gcjit', 'gc100'),
                ('mecreal', 'mec'), ('m1', 'gc100'), ('m1var', 'm1'), ('m1var', 'gc100'), ('two', 'u20'),
                ('two', 'rand'), ('lr30', 'u20'), ('p100', 'u20')]
      else:
        named = [('gcvar', 'gc100'), ('gcshear', 'gc100'), ('gcjit', 'gc100'), ('mecreal', 'mec')]
        desc = [('prop10', 'u20'), ('mec', 'u20'), ('gard', 'u20'), ('side', 'u20'), ('prop27', 'u20'),
                ('rand', 'u20'), ('two', 'u20'), ('lr30', 'u20'), ('p100', 'u20'), ('gcvar3', 'gc100'),
                ('m1var', 'm1'), ('m1', 'gc100'), ('u20', 'gc100'), ('two', 'rand'), ('prop27', 'rand'),
                ('gcvar3', 'gcvar'), ('m1var', 'gc100')]
      blk = contrast_block(sc, named, desc)
      blk['many_vs_one'] = many_vs_one(sc)
      old = old_reference(mark)
      blk['rerun_check'] = {c: paired(sc[c], old[c]) for c in old if c in sc}
      if all(c in old and c in sc for c in ('u20', 'gc100')):
        # The lead of the 20 cm code over the grid-only code: in the runs of October, and how it differs here.
        both = sorted(set(old['u20']) & set(old['gc100']) & set(sc['u20']) & set(sc['gc100']))
        blk['rerun_check']['old_gap'] = paired({s: old['u20'][s] for s in both}, {s: old['gc100'][s] for s in both})
        blk['rerun_check']['gap_change'] = paired({s: sc['u20'][s] - sc['gc100'][s] for s in both},
                                                  {s: old['u20'][s] - old['gc100'][s] for s in both})
        if mark == top:      # the same difference of the two leads on the way from the first mark to this one
          at = {}
          for m2 in range(min(marks) + 100, top, 100):
            s2, o2 = scores_at(runs, 'open', 'ffb', m2, 25), old_reference(m2)
            if all(c in s2 and c in o2 for c in ('u20', 'gc100')):
              b2 = sorted(set(o2['u20']) & set(o2['gc100']) & set(s2['u20']) & set(s2['gc100']))
              at[str(m2)] = paired({s: s2['u20'][s] - s2['gc100'][s] for s in b2},
                                   {s: o2['u20'][s] - o2['gc100'][s] for s in b2})
          blk['rerun_check']['gap_change_at'] = at
      S['open'][str(mark)] = blk
    # ----- door room
    sc = scores_at(runs, 'door', 'ffb', mark, 25)
    if sc:
      named = [('u20', 'gc100'), ('prop10', 'u20'), ('mec', 'u20')]
      desc = [('rand', 'u20'), ('gard', 'u20'), ('gc100', 'none'), ('u20', 'none'),
              ('gcvar3', 'gc100'), ('mecreal', 'mec'), ('mecreal', 'gc100')]      # block dx (not in the plan)
      blk = contrast_block(sc, named if mark == top else [], desc if mark == top else named + desc)
      blk['many_vs_one'] = None
      so = scores_at(runs, 'open', 'ffb', mark, 25)
      if all(c in so for c in ('prop10', 'u20')) and all(c in sc for c in ('prop10', 'u20')):
        seeds = sorted(set(sc['prop10']) & set(sc['u20']) & set(so['prop10']) & set(so['u20']))
        blk['room_interaction'] = dict(one_sample(
            [(sc['prop10'][s] - sc['u20'][s]) - (so['prop10'][s] - so['u20'][s]) for s in seeds]),
            name='(prop10 - u20) door - open', seed_ids=seeds)
      S['door'][str(mark)] = blk
  # the door room's go / no-go mark
  sc = scores_at(runs, 'door', 'ffb', 100, 25)
  if sc:
    S['door']['100'] = contrast_block(sc, [], [('gc100', 'none'), ('u20', 'none'), ('u20', 'gc100')])

  # ----- final 200-episode tests and lesions
  for env, key in (('open', 'open'), ('door', 'door')):
    for budget in sorted({b for r in runs.values() if r['env'] == env and r['arm'] == 'ffb' for b in r['evals_at']}):
      ft = final_tests(runs, env, 'ffb', budget)
      if ft:
        intact = {c: {s: ev['intact'] for s, ev in v.items()} for c, v in ft.items()}
        S[key].setdefault('final_test', {})[str(budget)] = dict(
            contrast_block(intact, [], [(c, 'u20') for c in intact if c != 'u20']), lesions=lesions(ft),
            search=search_and_return(runs, env, 'ffb', budget))

  # ----- LSTM agents on the room mixture
  for mark in lstm_marks:
    sc = scores_at(runs, 'mix', 'lstm', mark, 50)
    if sc:
      S['lstm'][str(mark)] = contrast_block(sc, [], [('u20', 'gc100'), ('prop10', 'u20'), ('mec', 'u20'),
                                                      ('prop10', 'gc100'), ('mec', 'gc100'),
                                                      ('gcvar3', 'gc100'), ('mecreal', 'mec'), ('mecreal', 'gc100')])
  ft = final_tests(runs, 'mix', 'lstm', max(lstm_marks))
  if ft:
    intact = {c: {s: ev['intact'] for s, ev in v.items()} for c, v in ft.items()}
    S['lstm']['final_test'] = dict(contrast_block(intact, [], [('u20', 'gc100'), ('prop10', 'u20'), ('mec', 'u20')]),
                                   lesions=lesions(ft))

  S['learned'] = learned(runs)
  S['lattice'] = learned_lattice(runs, marks)
  course = lattice_course(runs, top)
  if course:
    S['lattice']['course'] = {'open': course}

  # ----- learned-look-ahead agents: score against the fixed codes
  for env in ('open', 'door'):
    for mark in marks:
      sc = {}
      for r in runs.values():
        if r['learn'] == 2 and r['env'] == env and r['frames_done'] >= mark * M - 1.5 * M:
          s, n = window(r['fr'], r['ret'], (mark - 25) * M, mark * M)
          if n:
            sc.setdefault(r['code'], {})[r['seed']] = s
      fixed = scores_at(runs, env, 'ffb', mark, 25)
      if sc:
        S['learned'].setdefault('scores', {}).setdefault(env, {})[str(mark)] = dict(
            codes={c: group_mean(v) for c, v in sc.items()},
            vs={ref: {c: paired(sc[c], fixed[ref]) for c in sc} for ref in ('gc100', 'u20') if ref in fixed})
  for mark in lstm_marks:            # the same for the LSTM agents on the room mixture (50 M window)
    sc = {}
    for r in runs.values():
      if r['learn'] == 2 and r['env'] == 'mix' and r['frames_done'] >= mark * M - 1.5 * M:
        s, n = window(r['fr'], r['ret'], (mark - 50) * M, mark * M)
        if n:
          sc.setdefault(r['code'], {})[r['seed']] = s
    fixed = scores_at(runs, 'mix', 'lstm', mark, 50)
    if sc:
      S['learned'].setdefault('scores', {}).setdefault('mix', {})[str(mark)] = dict(
          codes={c: group_mean(v) for c, v in sc.items()},
          vs={ref: {c: paired(sc[c], fixed[ref]) for c in sc} for ref in ('gc100', 'u20') if ref in fixed})

  json.dump(S, open(os.path.join(args.out, 'summary.json'), 'w'), indent=1)

  # ----- data files
  with open(os.path.join(args.out, 'data', 'scores.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['run', 'block', 'code', 'room', 'agent', 'seed', 'frames_planned_M', 'frames_done_M', 'mark_M',
                'window_M', 'training_score', 'episodes_in_window'])
    for r in sorted(runs.values(), key=lambda r: (r['tag'], r['name'])):
      for mark in ([100] + marks if r['arm'] == 'ffb' else lstm_marks):
        win = 25 if r['arm'] == 'ffb' else 50
        if r['frames_done'] >= mark * M - 1.5 * M:
          s, n = window(r['fr'], r['ret'], (mark - win) * M, mark * M)
          w.writerow([r['name'], r['tag'], r['code'], r['env'], r['arm'], r['seed'], r['budget'] // M,
                      round(r['frames_done'] / M, 1), mark, win, round(s, 3), n])
  with open(os.path.join(args.out, 'data', 'curves.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['run', 'frames_lo_M', 'frames_hi_M', 'episodes', 'training_score'])
    for r in sorted(runs.values(), key=lambda r: (r['tag'], r['name'])):
      if not len(r['fr']):
        continue
      edges = np.arange(0, r['fr'].max() + 10 * M, 10 * M)
      idx = np.digitize(r['fr'], edges, right=True)
      for k in range(1, len(edges)):
        m = idx == k
        if m.sum() >= 20:
          w.writerow([r['name'], int(edges[k - 1] // M), int(edges[k] // M), int(m.sum()), round(float(r['ret'][m].mean()), 3)])
  with open(os.path.join(args.out, 'data', 'final_tests.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['run', 'code', 'room', 'agent', 'seed', 'trained_M', 'probe', 'score', 'path_efficiency',
                'first_goal_step', 'returns_per_1000_steps'])
    for r in sorted(runs.values(), key=lambda r: (r.get('first_tag', r['tag']), r['name'])):
      for trained, evals in sorted(r['evals_at'].items()):
        for probe, v in sorted(evals.items()):
          w.writerow([r['name'], r['code'], r['env'], r['arm'], r['seed'], trained, probe, round(v['score'], 3),
                      None if v['path_eff'] is None else round(v['path_eff'], 4),
                      None if v['first_goal'] is None else round(v['first_goal'], 1),
                      None if v['post_rate'] is None else round(v['post_rate'], 4)])
  with open(os.path.join(args.out, 'data', 'learned_lookaheads.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['run', 'start', 'room', 'seed', 'frames_M', 'module1_cm', 'module2_cm', 'module3_cm', 'module4_cm'])
    for name, v in sorted(S['learned']['runs'].items()):
      for row in v['traj']:
        w.writerow([name, v['code'], v['env'], v['seed'], round(row[0] / M, 1)] + [round(x, 3) for x in row[1:]])

  with open(os.path.join(args.out, 'data', 'learned_lattice.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['run', 'code', 'room', 'seed', 'frames_M', 'spacing_sd_percent', 'orientation_sd_deg'])
    for name, v in sorted(S['lattice']['runs'].items()):
      for row in v['traj']:
        w.writerow([name, v['code'], v['env'], v['seed'], round(row[0] / M, 1), round(row[1], 4), round(row[2], 4)])
  if S['lattice'].get('course'):
    with open(os.path.join(args.out, 'data', 'trained_course.csv'), 'w', newline='') as f:
      w = csv.writer(f)
      w.writerow(['code', 'room', 'frames_M', 'agents', 'training_score', 'training_score_sem', 'spacing_sd_percent',
                  'orientation_sd_deg'])
      for env, cr in sorted(S['lattice']['course'].items()):
        for code in sorted(cr['scores']):
          for mark in cr['marks']:
            g, sp = cr['scores'][code].get(str(mark)), cr['spread'].get(code, {}).get(str(mark))
            if g and g['n']:
              w.writerow([code, env, mark, g['n'], round(g['mean'], 3), None if g['sem'] is None else round(g['sem'], 3)]
                         + ([round(sp[k]['mean'], 4) for k in LAT_KEYS[:2]] if sp else [None, None]))

  write_results_md(S, os.path.join(args.out, 'RESULTS.md'))
  print(f'{len(runs)} runs; wrote', os.path.join(args.out, 'summary.json'))
  for t, p in S['progress'].items():
    print(f'  {t}: {p["n"]} runs, frames {p["frames_min"]:.0f}-{p["frames_max"]:.0f} M, {p["evaluated"]} with final test')


# ------------------------------------------------------------------ tables
def f1(x, nd=1):
  return '–' if x is None or x != x else f'{x:.{nd}f}'


def sg(x, nd=1):
  return '–' if x is None or x != x else f'{x:+.{nd}f}'.replace('-', '−')


def fp(p):
  if p is None or p != p:
    return '–'
  return '< 0.001' if p < 0.001 else f'{p:.3f}' if p < 0.1 else f'{p:.2f}'


def stat_row(label, t, nd=1):
  ci = '–' if t.get('ci95') is None else f'{sg(t["diff"] - t["ci95"], nd)} to {sg(t["diff"] + t["ci95"], nd)}'
  return (f'| {label} | {f1(t.get("a"), nd)} | {f1(t.get("b"), nd)} | {sg(t["diff"], nd)} ± {f1(t.get("sem"), nd)} | {ci} | '
          f'{fp(t.get("p"))} | {fp(t.get("p_holm"))} | {fp(t.get("p_flip"))} | {t["pos"]}/{t["n"]} |')


HEAD = ('| comparison | first | second | difference ± SEM | 95 % CI | p (paired t) | p (Holm) | p (sign flip) | '
        'seeds higher |\n|---|---|---|---|---|---|---|---|---|')


def lab(code):
  return f'{LABEL.get(code, code)} (`{code}`)'


def code_table(blk, order):
  rows = ['| code | agents | training score ± SEM | vs 20 cm ahead | vs grid only |', '|---|---|---|---|---|']
  for c in order:
    if c not in blk['codes']:
      continue
    g = blk['codes'][c]
    cells = []
    for ref in ('u20', 'gc100'):
      t = blk['vs'].get(ref, {}).get(c)
      cells.append('–' if t is None or t.get('diff') is None else
                   f'{sg(t["diff"])} ± {f1(t.get("sem"))} (p {fp(t.get("p"))}, {t["pos"]}/{t["n"]})')
    rows.append(f'| {lab(c)} | {g["n"]} | {f1(g["mean"])} ± {f1(g["sem"])} | {cells[0]} | {cells[1]} |')
  return '\n'.join(rows)


def write_results_md(S, path):
  L = ['# Code variations: all tables', '',
       'Generated by `python -m scripts.codes.analyse`. Scores are training scores (mean reward per episode over the '
       'last 25 M frames before the mark, 10 points per goal) unless a table says "final test". Differences are '
       'first minus second, paired within seed. Named comparisons are the ones fixed in [PLAN.md](PLAN.md).', '']
  order = list(OPEN_CORE) + list(OPEN_SCREEN) + ['none']
  for env, title in (('open', 'Open room'), ('door', 'Door room')):
    for mark in sorted([k for k in S[env] if k.isdigit()], key=int):
      blk = S[env][mark]
      L += [f'## {title}, {mark} M frames', '', code_table(blk, order), '']
      if blk.get('named'):
        L += ['Named comparisons:', '', HEAD] + [stat_row(t['name'], t) for t in blk['named']] + ['']
      if blk.get('descriptive'):
        L += ['Descriptive:', '', HEAD] + [stat_row(t['name'], t) for t in blk['descriptive']] + ['']
      for k in ('many_vs_one', 'room_interaction'):
        t = blk.get(k)
        if t:
          L += [f'{t["name"]}: {sg(t["diff"])} ± {f1(t.get("sem"))} (95 % CI {sg(t["diff"] - t["ci95"])} to '
                f'{sg(t["diff"] + t["ci95"])}, p {fp(t.get("p"))}, {t["pos"]}/{t["n"]} seeds).', '']
      if blk.get('rerun_check'):
        rc = blk['rerun_check']
        L += ['Rerun check (these runs minus the runs of October with the same seeds). Up to 300 M frames the two '
              'sets are the same procedure. The October runs were then trained on from their weights with a freshly '
              'started optimizer, the runs here train to 600 M without a stop:', '', HEAD]
        L += [stat_row(f'{c}: new - old', t) for c, t in rc.items() if c in ('gc100', 'u20')]
        if 'old_gap' in rc:
          L += [stat_row('u20 - gc100 in the runs of October', rc['old_gap'])]
          L += [stat_row(f'u20 - gc100: new - old, at {m2} M', t) for m2, t in rc.get('gap_change_at', {}).items()]
          L += [stat_row('u20 - gc100: new - old', rc['gap_change'])]
        L += ['']
    for budget, ft in sorted(S[env].get('final_test', {}).items(), key=lambda kv: int(kv[0])):
      L += [f'## {title}, final test of the runs trained for {budget} M frames', '', code_table(ft, order), '',
            'Cost of switching inputs off at test time (points lost, mean ± SEM over agents). "predictive cells, '
            'beyond random" = score with 169 random grid cells off minus score with the predictive cells off.', '',
            '| code | predictive cells, beyond random | look-aheads set to zero | whole code off | goal code off |',
            '|---|---|---|---|---|']
      for c in order:
        le = ft['lesions'].get(c)
        if le:
          cell = lambda k: '–' if k not in le or le[k].get('diff') is None else f'{sg(le[k]["diff"])} ± {f1(le[k].get("sem"))}'
          L.append(f'| {lab(c)} | {cell("pgc_specific")} | {cell("pgc_as_gc")} | {cell("no_code")} | {cell("no_goal")} |')
      L.append('')
  if S['lstm']:
    for mark in sorted([k for k in S['lstm'] if k.isdigit()], key=int):
      blk = S['lstm'][mark]
      L += [f'## LSTM agents on the room mixture, {mark} M frames (training score over the last 50 M frames)', '',
            code_table(blk, LSTM_CODES), '', HEAD] + [stat_row(t['name'], t) for t in blk['descriptive']] + ['']
    if 'final_test' in S['lstm']:
      L += ['## LSTM agents, final test on the mixture', '', code_table(S['lstm']['final_test'], LSTM_CODES), '']
  if S['learned']['groups']:
    L += ['## Trainable look-aheads (mean over the last 25 M frames)', '',
          '| start, room | agents | module 1 (40 cm) | module 2 (57 cm) | module 3 (81 cm) | module 4 (115 cm) | as fraction of spacing |',
          '|---|---|---|---|---|---|---|']
    for k, g in sorted(S['learned']['groups'].items()):
      L.append(f'| {k} | {g["n"]} | ' + ' | '.join(f'{f1(m)} ± {f1(s)} cm' for m, s in zip(g['mean_cm'], g['sem_cm']))
               + ' | ' + ', '.join(f1(x, 2) for x in g['frac']) + ' |')
    L.append('')
    for env, d in S['learned'].get('scores', {}).items():
      for mark, v in d.items():
        L += [f'Scores of the agents with trainable look-aheads, {dict(mix="room mixture (LSTM agents)").get(env, env + " room")}, {mark} M frames: '
              + '; '.join(f'{c} {f1(g["mean"])} ± {f1(g["sem"])} (n {g["n"]})' for c, g in v['codes'].items()) + '.', '']
  T = S.get('lattice') or {}
  for env, by_mark in sorted(T.get('spread', {}).items()):
    for mark, blk in sorted(by_mark.items(), key=lambda kv: int(kv[0])):
      last = int(mark) == max(int(m_) for m_ in by_mark)
      L += [f'## Trainable spacing and orientation, {env} room, {mark} M frames', '',
            'Exploratory: every number here is an estimate with its interval, and none is a planned test '
            '([PLAN.md](PLAN.md)).' + ('' if last else ' The plan reads the last mark only and shows this mark in '
                                       'the curves only. These tables are not a readout of the plan.'), '',
            'Spread within a module (SD over its 128 cells, mean of the four modules) and the mean change of each '
            'module. The codes ending in `X` are the noise controls (random sign on the gradient). "Both together" '
            'is the SD of the displacement of a firing field that lies 1 m from the centre of the room.', '',
            '| code | agents | spacing SD (% of spacing) | orientation SD (degrees) | both together (cm at 1 m) | '
            'mean spacing change per module (%) | size of the orientation change per module (degrees) | cells at the ±50 % limit |',
            '|---|---|---|---|---|---|---|---|']
      for c, g in sorted(blk['codes'].items()):
        L.append(f'| {lab(c)} | {g["lat_s_sd"]["n"]} | {f1(g["lat_s_sd"]["mean"], 2)} ± {f1(g["lat_s_sd"]["sem"], 2)} | '
                 f'{f1(g["lat_o_sd"]["mean"], 2)} ± {f1(g["lat_o_sd"]["sem"], 2)} | {f1(g["both"]["mean"], 2)} | '
                 + ', '.join(sg(g[f'lat_s_mean_m{m}']['mean'], 2) for m in range(4)) + ' | '
                 + ', '.join(f1(x['mean'], 2) for x in blk['module_means'][c]['o_abs']) + ' | '
                 + f'{f1(100 * g["lat_s_clamped"]["mean"], 2)} % |')
      L += ['', 'Spread per module (SD, modules with 40, 57, 81 and 115 cm spacing):', '',
            '| code | spacing SD per module (%) | orientation SD per module (degrees) |', '|---|---|---|']
      for c, g in sorted(blk['codes'].items()):
        L.append(f'| {lab(c)} | ' + ', '.join(f1(g[f'lat_s_sd_m{m}']['mean'], 2) for m in range(4)) + ' | '
                 + ', '.join(f1(g[f'lat_o_sd_m{m}']['mean'], 2) for m in range(4)) + ' |')
      L.append('')
      for tr, d in sorted(blk.get('pairs', {}).items()):
        L += [f'`{tr}` against its noise control:', '', HEAD]
        L += [stat_row(f'{k_}: trained - control', d[k], 2) for k, k_ in
              (('lat_s_sd', 'spacing SD (%)'), ('lat_o_sd', 'orientation SD (degrees)'), ('both', 'both together (cm at 1 m)'))]
        ex = d['excess_spacing_over_orientation']
        ci = lambda g: (f'{f1(g["mean"] - stats.t.ppf(0.975, g["n"] - 1) * g["sem"], 2)} to '
                        f'{f1(g["mean"] + stats.t.ppf(0.975, g["n"] - 1) * g["sem"], 2)}') if g.get('sem') is not None else '–'
        L += ['', f'Trained spread as a multiple of the control (mean ± SEM, 95 % interval; noise alone gives about 1.15, '
              f'so it counts as above the control from about 1.2): spacing {f1(d["lat_s_sd_ratio"]["mean"], 2)} ± '
              f'{f1(d["lat_s_sd_ratio"]["sem"], 2)} ({ci(d["lat_s_sd_ratio"])}), orientation '
              f'{f1(d["lat_o_sd_ratio"]["mean"], 2)} ± {f1(d["lat_o_sd_ratio"]["sem"], 2)} ({ci(d["lat_o_sd_ratio"])}). '
              f'Spread beyond chance (against {LAT_NOISE_VAR} times the variance of the control): spacing '
              f'{f1(d["beyond_s"]["mean"], 2)} ± {f1(d["beyond_s"]["sem"], 2)} %, orientation {f1(d["beyond_o"]["mean"], 2)} ± '
              f'{f1(d["beyond_o"]["sem"], 2)} degrees. Their balance, spacing over orientation (1 = equal, a recorded '
              f'module 3.4): {f1(ex["mean"], 2)} ± {f1(ex["sem"], 2)} ({ex["n"]} agents).', '']
        if 'before' in d:
          L += [f'Is the part beyond chance still rising? At {d["before"]["mark"]} M frames it was '
                f'{f1(d["before"]["beyond_s"]["mean"], 2)} ± {f1(d["before"]["beyond_s"]["sem"], 2)} % (spacing) and '
                f'{f1(d["before"]["beyond_o"]["mean"], 2)} ± {f1(d["before"]["beyond_o"]["sem"], 2)} degrees (orientation). '
                f'Change since then, paired within seed:', '', HEAD,
                stat_row(f'spacing beyond chance (%): {mark} M - {d["before"]["mark"]} M', d['rise_s'], 2),
                stat_row(f'orientation beyond chance (degrees): {mark} M - {d["before"]["mark"]} M', d['rise_o'], 2), '']
      s3 = blk.get('steps3') or {}
      if s3.get('trained') and s3.get('control'):
        g2 = lambda g: f'{f1(g["mean"], 2)} ± {f1(g["sem"], 2)} (n {g["n"]})'
        L += ['Three times the steps, three times the spread? Large steps over small steps, per agent (mean ± SEM): '
              f'controls, spacing {g2(s3["control"]["lat_s_sd"])} and orientation {g2(s3["control"]["lat_o_sd"])}; '
              f'trained, spacing {g2(s3["trained"]["lat_s_sd"])} and orientation {g2(s3["trained"]["lat_o_sd"])}'
              + (f'; the part of the trained arms beyond chance, spacing {g2(s3["trained"]["beyond_s"])} and orientation '
                 f'{g2(s3["trained"]["beyond_o"])}' if 'beyond_s' in s3['trained'] else '') + '.', '']
      if blk.get('module_means'):
        L += ['Mean spacing change of each module over the agents (%, mean ± SEM, 95 % interval, agents with a positive '
              'change), and the mean size of its orientation change (degrees):', '',
              '| code | 40 cm | 57 cm | 81 cm | 115 cm | orientation, size |', '|---|---|---|---|---|---|']
        mci = lambda t: '–' if t.get('ci95') is None else f'{sg(t["diff"] - t["ci95"], 2)} to {sg(t["diff"] + t["ci95"], 2)}'
        for c, mm in sorted(blk['module_means'].items()):
          L.append(f'| {lab(c)} | ' + ' | '.join(f'{sg(t["diff"], 2)} ± {f1(t.get("sem"), 2)} ({mci(t)}; {t["pos"]}/{t["n"]})' for t in mm['s'])
                   + ' | ' + ', '.join(f1(g['mean'], 2) for g in mm['o_abs']) + ' |')
        L.append('')
      sc = T.get('scores', {}).get(env, {}).get(mark)
      if sc:
        L += ['Training scores:', '', HEAD]
        L += [stat_row(f'{tr} - its noise control', t) for tr, t in sorted(sc.get('pairs', {}).items())]
        L += [stat_row(name, t) for name, t in sc.get('cross', {}).items()]
        for ref in LAT_REF:
          for c in sorted(sc['codes']):
            if c in sc['vs'].get(ref, {}):
              L.append(stat_row(f'{c} - {ref}', sc['vs'][ref][c]))
        L.append('')
    ft = T.get('final_test', {}).get(env)
    if ft:
      L += [f'Final 200-episode test of these agents ({env} room): '
            + '; '.join(f'{c} {f1(g["intact"]["mean"])} ± {f1(g["intact"]["sem"])}'
                        + (f', goal code off {f1(g["no_goal"]["mean"])}' if 'no_goal' in g else '') for c, g in sorted(ft.items())) + '.', '']
  for env, cr in sorted(T.get('course', {}).items()):
    head = '| code | agents | ' + ' | '.join(f'{m} M' for m in cr['marks']) + ' |'
    rule = '|---|---|' + '---|' * len(cr['marks'])
    order = [c for c in LAT_REF[:1] + tuple(c for p in TRAINED_GRID for c in (p[1], p[0])) + LAT_REF[1:] if c in cr['scores']]
    L += [f'## Trainable spacing and orientation, {env} room: the runs every {COURSE_STEP_M} M frames', '',
          'How the runs unfolded. The plan reads the scores at the last mark only ([PLAN.md](PLAN.md)). The earlier '
          'columns are the learning curves as numbers, not a readout of the plan.', '',
          'Training score (mean over the last 25 M frames before the point) ± SEM over the agents:', '', head, rule]
    for c in order:
      by = cr['scores'][c]
      ns = sorted({g['n'] for g in by.values()})
      L.append(f'| {lab(c)} | {ns[0] if len(ns) == 1 else f"{ns[0]} to {ns[-1]}"} | '
               + ' | '.join(f'{f1(by[str(m)]["mean"])} ± {f1(by[str(m)]["sem"])}' if str(m) in by else '–' for m in cr['marks']) + ' |')
    L += ['', 'Spread within a module at the same points (SD of spacing in % of the module spacing / SD of orientation '
          'in degrees, mean over the agents):', '', '| code | ' + ' | '.join(f'{m} M' for m in cr['marks']) + ' |',
          '|---|' + '---|' * len(cr['marks'])]
    for c in order:
      by = cr['spread'].get(c)
      if by:
        L.append(f'| {lab(c)} | ' + ' | '.join(
            f'{f1(by[str(m)]["lat_s_sd"]["mean"], 2)} / {f1(by[str(m)]["lat_o_sd"]["mean"], 2)}' if str(m) in by else '–'
            for m in cr['marks']) + ' |')
    L.append('')
  open(path, 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
  main()
