"""Fill the numbers of the code-variation write-up from results/code_variations/summary.json.

README.template.md (the short page) and DETAILS.template.md (methods, all
statistics, caveats) hold the text; every number is a placeholder {{...}}
evaluated against the summary, so the pages cannot drift from the data.
The trainable spacing and orientation (block tg) also has a page of its own,
results/trainable_grid/README.template.md, filled from the same summary.

Helpers (room = 'open' | 'door' | 'lstm'; mark = frames in millions):
  sc(room, mark, code)          mean training score            '31.2'
  gl(room, mark, code)          the same in goals per episode  '3.1'
  c(room, mark, 'a - b')        the paired comparison a - b (a dict)
  d(x)    '+1.2 ± 0.9'          ci(x)  '−0.9 to +3.3'          dci(x) '+1.2 (95 % CI −0.9 to +3.3)'
  p(x)    'p = 0.21'            ph(x)  Holm-corrected p        k(x)   '6 of 8'
  within(x)                     '± 2.1' : the half-width of the 95 % confidence interval
  pct(a, b)                     how many per cent a is above b
  la(group, m)                  learned look-ahead of module m (0-3) in cm, group e.g. 'lzero_open'
  laf(group, m)                 the same as a fraction of the module spacing
  has(room, mark, code, ...)    True when these codes have all 8 agents at that mark
  pick(x, pos, neg, null)       one of three wordings: x clearly above zero, clearly below, or neither
                                (Holm-corrected p for a named comparison, else the uncorrected p; 0.05)
  row(label, room, mark, 'a - b')   one line of the table of short answers
  lost(room, budget, code, probe)   points lost in the final test with an input switched off (default: the goal code)
  without(room, budget, code, probe)   the test score with that input switched off
  tested(room, budget)              the codes whose 8 agents all have a final test at that budget
  sr(room, budget, code, what)      'first_goal' (step of the first goal), 'returns' (goals per 1000 steps after it)
                                    or 'returns_no_goal' (the same with the goal code off), from the final test
  S, D (door_eval.json), L (lstm_rooms.json) are available as dicts.

A block of lines between <!--IF expr--> and <!--END--> (each on its own line) is kept only if expr is true.

  python -m scripts.codes.render_readme
"""
import argparse
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def fmt_p(pv):
  if pv is None or pv != pv:
    return 'p –'
  return 'p < 0.001' if pv < 0.001 else f'p = {pv:.3f}' if pv < 0.1 else f'p = {pv:.2f}'


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--dir', default=os.path.join(ROOT, 'results', 'code_variations'))
  ap.add_argument('--page', default=None, help='folder of the page on the trainable spacing and orientation '
                  '(default: results/trainable_grid when --dir is the default, else no such page is written)')
  args = ap.parse_args()
  main_dir = os.path.join(ROOT, 'results', 'code_variations')
  page_dir = args.page or (os.path.join(ROOT, 'results', 'trainable_grid')
                           if os.path.abspath(args.dir) == os.path.abspath(main_dir) else None)
  S = json.load(open(os.path.join(args.dir, 'summary.json')))

  def opt(name):
    p = os.path.join(args.dir, 'data', name)
    return json.load(open(p)) if os.path.exists(p) else {}
  D, L = opt('door_eval_summary.json'), opt('lstm_rooms_summary.json')

  def n(x, nd=1):
    return '??' if x is None or x != x else f'{x:.{nd}f}'

  def sg(x, nd=1):
    return '??' if x is None or x != x else f'{x:+.{nd}f}'.replace('-', '−')

  def blk(room, mark):
    return S[room][str(mark)]

  def score(room, mark, code):
    return blk(room, mark)['codes'][code]['mean']

  def comp(room, mark, name):
    b = blk(room, mark)
    for t in b.get('named', []) + b.get('descriptive', []):
      if t['name'] == name:
        return t
    a, ref = [x.strip() for x in name.split(' - ')]
    if ref in b.get('vs', {}) and a in b['vs'][ref]:
      return b['vs'][ref][a]
    raise KeyError(f'no comparison {name!r} in {room} at {mark} M')

  helpers = dict(
      S=S, D=D, L=L, n=n, sg=sg, fmt_p=fmt_p, blk=blk, score=score,
      sc=lambda room, mark, code, nd=1: n(score(room, mark, code), nd),
      gl=lambda room, mark, code, nd=1: n(score(room, mark, code) / 10.0, nd),
      c=comp,
      d=lambda x, nd=1: f'{sg(x["diff"], nd)} ± {n(x["sem"], nd)}',
      ci=lambda x, nd=1: f'{sg(x["diff"] - x["ci95"], nd)} to {sg(x["diff"] + x["ci95"], nd)}',
      dci=lambda x, nd=1: f'{sg(x["diff"], nd)} (95 % CI {sg(x["diff"] - x["ci95"], nd)} to {sg(x["diff"] + x["ci95"], nd)})',
      within=lambda x, nd=1: f'± {n(x["ci95"], nd)}',
      p=lambda x: fmt_p(x.get('p')),
      ph=lambda x: fmt_p(x.get('p_holm')),
      pf=lambda x: fmt_p(x.get('p_flip')),
      k=lambda x: f'{x["pos"]} of {x["n"]}',
      pct=lambda a, b, nd=0: n(100.0 * (a / b - 1.0), nd),
      la=lambda group, m, nd=1: n(S['learned']['groups'][group]['mean_cm'][m], nd),
      laf=lambda group, m, nd=2: n(S['learned']['groups'][group]['frac'][m], nd),
      sum=sum, max=max, min=min, len=len, abs=abs, str=str, int=int, sorted=sorted, round=round, zip=zip,
      range=range, enumerate=enumerate, float=float, all=all, any=any)

  # cost: what the controller's watchers counted (list prices), per block
  costs = {}
  for tag in ('oc', 'os', 'dr', 'tr', 'lstm', 'trl', 'ox', 'dx', 'lx', 'tg'):
    for name in ('cost.remote.json', 'cost.json'):
      p = os.path.join(ROOT, 'runs_codes', tag, name)
      if os.path.exists(p):
        try:
          costs[tag] = json.load(open(p))['usd']
          break
        except Exception:      # noqa: BLE001
          pass
  helpers['costs'] = costs

  def has(room, mark, *codes):
    """True when every one of these codes has all 8 agents at that mark."""
    b = S.get(room, {}).get(str(mark), {}).get('codes', {})
    return all(c in b and b[c]['n'] >= 8 for c in codes)

  def pick(x, pos, neg, null):
    """One of three wordings for a paired comparison: clearly above zero, clearly below zero, or neither.
    Uses the Holm-corrected p when the comparison is a named one, else the uncorrected p; threshold 0.05."""
    pv_ = x.get('p_holm', x.get('p'))
    if pv_ is not None and pv_ < 0.05:
      return pos if x['diff'] > 0 else neg
    return null

  def verdict(x, pos='higher', neg='lower', null='no clear difference'):
    return pick(x, pos, neg, null)

  def row(label, room, mark, name, pos='higher', neg='lower'):
    """One line of the table of short answers."""
    try:
      x = comp(room, mark, name)
    except KeyError:
      return f'| {label} | – | – | still running |'
    if x.get('n', 0) < 8:
      return f'| {label} | – | – | still running |'
    return (f'| {label} | {sg(x["diff"])} ± {n(x["sem"])} | {x["pos"]} of {x["n"]} | '
            f'{verdict(x, pos, neg)} |')
  helpers.update(pick=pick, verdict=verdict, row=row)

  def tests(room, budget):
    ft = S[room].get('final_test', {})
    return ft[str(budget)] if str(budget) in ft else ft      # the LSTM block has one budget

  def lost(room, budget, code, probe='no_goal'):
    """Points lost in the final test when an input is switched off (no_goal, no_code, pgc_as_gc, pgc_specific)."""
    return tests(room, budget)['lesions'][code][probe]['diff']

  def without(room, budget, code, probe='no_goal'):
    """Test score with that input switched off."""
    return tests(room, budget)['codes'][code]['mean'] - lost(room, budget, code, probe)

  def tested(room, budget):
    """The codes with a final test of all 8 agents at that budget."""
    return [c_ for c_, g in tests(room, budget).get('codes', {}).items() if g['n'] >= 8]

  def sr(room, budget, code, what='returns'):
    """Search and return in the final test: 'first_goal' (step of the first goal of an episode), 'returns'
    (goals per 1000 steps after it) or 'returns_no_goal' (the same with the goal code switched off)."""
    return tests(room, budget)['search'][code][what]['mean']
  helpers.update(lost=lost, without=without, tested=tested, sr=sr, tests=tests)
  refilled = opt('refilled_tests.json') or []
  helpers.update(has=has, refilled=refilled, n_refilled=sum(len(x['tests']) for x in refilled))

  # ---------------------------------------------------------------- trainable spacing and orientation (block tg)
  T = S.get('lattice') or {}
  TG_ARMS = ('lgridX', 'lgrid', 'lgrid3X', 'lgrid3')
  TG_CONTROL = {p_[0]: p_[1] for p_ in T.get('pairs', [])}

  agents = lambda k: f'{k} agent' + ('' if k == 1 else 's')

  def tg_blk(kind, mark=None):
    return T.get(kind, {}).get('open', {}).get(str(mark or max(S['marks'])), {})

  def tg_done(mark=None):
    """True when all four arms of block tg have 8 agents with a score and a spread at that mark."""
    sc_, sp_ = tg_blk('scores', mark).get('codes', {}), tg_blk('spread', mark).get('codes', {})
    if not all(sc_.get(c_, {}).get('n', 0) >= 8 and sp_.get(c_, {}).get('lat_s_sd', {}).get('n', 0) >= 8
               for c_ in TG_ARMS):
      return False
    # and every run has been trained to the mark (a run that stopped up to 1.5 M frames short would still be counted)
    top = (mark or max(S['marks'])) * 1e6
    return all(r_['frames'] >= top - 0.5e6 for r_ in T.get('runs', {}).values() if r_['code'] in TG_ARMS)

  def tg_running():
    """The block has been launched and is not complete yet."""
    return os.path.exists(os.path.join(ROOT, 'runs_codes', 'tg', 'plan.json')) and not tg_done()

  def tg(code, what, mark=None):
    """A group mean of block tg: 'score', or the spread within a module: 's' (SD of spacing, % of the module
    spacing), 'o' (SD of orientation, degrees), 'both' (the two together, cm at 1 m from the room centre)."""
    if what == 'score':
      return tg_blk('scores', mark)['codes'][code]['mean']
    return tg_blk('spread', mark)['codes'][code][dict(s='lat_s_sd', o='lat_o_sd', both='both')[what]]['mean']

  def tgc(name, mark=None):
    """A paired score comparison of block tg, 'first - second': a trained arm against its control, an arm
    against a fixed code (gc100, gcvar, gcvar3), or one of the cross comparisons."""
    b = tg_blk('scores', mark)
    a, ref = [x.strip() for x in name.split(' - ')]
    if ref in b.get('vs', {}) and a in b['vs'][ref]:
      return b['vs'][ref][a]
    if TG_CONTROL.get(a) == ref and a in b.get('pairs', {}):
      return b['pairs'][a]
    return b['cross'][name]

  def tgs(trained, key, mark=None):
    """Spread of a trained arm against its control. Paired differences: 'lat_s_sd', 'lat_o_sd', 'both'.
    Group means: 'lat_s_sd_ratio', 'lat_o_sd_ratio' (multiples of the control), 'excess_spacing_over_orientation'."""
    return tg_blk('spread', mark)['pairs'][trained][key]

  def tg_beyond(trained, what='s', mark=None, before=False):
    """Spread of a trained arm beyond chance: mean over the agents of sqrt(trained^2 - 1.3 x control^2), 0 where
    that is negative (group mean with SEM; % of spacing for 's', degrees for 'o'). before=True: the same
    100 million frames before the mark."""
    p_ = tg_blk('spread', mark)['pairs'][trained]
    return (p_['before'] if before else p_)['beyond_' + what]

  def tg_rise(trained, what='s', mark=None):
    """Change of the spread beyond chance over the last 100 million frames before the mark, paired within seed."""
    return tg_blk('spread', mark)['pairs'][trained]['rise_' + what]

  def tg_steps3(kind, key, mark=None):
    """Large steps over small steps, per agent: kind 'trained' or 'control'; key 'lat_s_sd', 'lat_o_sd', and for
    the trained arms also 'beyond_s', 'beyond_o' (group mean with SEM)."""
    return tg_blk('spread', mark)['steps3'][kind][key]

  def tg_ci(g):
    """95 % interval of a group mean (mean and SEM over the agents), as 'a to b'."""
    from scipy import stats as st_
    h = st_.t.ppf(0.975, g['n'] - 1) * g['sem']
    return f'{n(g["mean"] - h, 2)} to {n(g["mean"] + h, 2)}'
  helpers.update(T=T, tg=tg, tgc=tgc, tgs=tgs, tg_done=tg_done, tg_running=tg_running, tg_rise=tg_rise,
                 tg_beyond=tg_beyond, tg_steps3=tg_steps3, tg_ci=tg_ci, LC=opt('learned_lattice_cells.json'))

  # ---------------------------------------------------------------- the page results/trainable_grid
  CR = (T.get('course') or {}).get('open', {})      # block tg every 100 M frames (description, not a readout)
  CR_ROWS = (('gc100', 'regular grid'), ('lgridX', 'small steps, random direction'), ('lgrid', 'small steps, trained'),
             ('lgrid3X', 'large steps, random direction'), ('lgrid3', 'large steps, trained'),
             ('gcvar', 'fixed spread of a recorded module'), ('gcvar3', 'fixed spread, three times that'))

  def crs(code, mark):
    """Mean training score of a code at a point of the run (last 25 M frames before it)."""
    return CR['scores'][code][str(mark)]['mean']

  def crlead(first, mark, second=None):
    """A code minus another at a point of the run, paired within seed (second: its control if not given)."""
    a, b = CR['scores'][first][str(mark)]['seeds'], CR['scores'][second or TG_CONTROL[first]][str(mark)]['seeds']
    ks = sorted(set(a) & set(b))
    if len(ks) < 8:
      raise ValueError(f'{first} at {mark} M: only {len(ks)} pairs')
    return sum(a[k_] - b[k_] for k_ in ks) / len(ks)

  def crrange(mark, codes=('gc100', 'lgridX', 'lgrid', 'lgrid3X', 'lgrid3')):
    """How far apart the mean scores of these codes are at a point of the run."""
    v = [crs(c_, mark) for c_ in codes]
    return max(v) - min(v)

  def t_course():
    """The page's table: the mean score of the seven codes at every point, and the two leads."""
    ms = CR['marks']
    if any(CR['scores'][code][str(m)]['n'] != 8 for code, _ in CR_ROWS for m in ms):
      raise ValueError('a code of the time course does not have 8 agents at every point')
    rows = ['| | ' + ' | '.join(f'{m} M' for m in ms) + ' |', '|---|' + '---|' * len(ms)]
    for code, name in CR_ROWS:
      if code in CR['scores']:
        bold = '**' if code in ('lgrid', 'lgrid3') else ''
        rows.append(f'| {bold}{name}{bold} | ' + ' | '.join(f'{bold}{n(crs(code, m))}{bold}' for m in ms) + ' |')
    for tr_, name in (('lgrid', 'small steps: trained minus random'), ('lgrid3', 'large steps: trained minus random')):
      rows.append(f'| *{name}* | ' + ' | '.join(f'*{sg(crlead(tr_, m))}*' for m in ms) + ' |')
    return '\n'.join(rows)

  def tgt(code, probe='intact'):
    """Mean score of an arm of block tg in the final test of 200 episodes (probe 'no_goal': goal code off)."""
    return T['final_test']['open'][code][probe]['mean']

  def tg_above(code, mark=None):
    """How many agents of an arm lie above the line that joins the averages of the three fixed codes in the plot
    of score against the spread reached (spacing and orientation together, cm at 1 m from the room centre)."""
    sc_, sp_ = tg_blk('scores', mark), tg_blk('spread', mark)['codes'][code]['both']['seeds']
    pts = [(T['fixed_spread'][r_]['both'], sc_['fixed'][r_]['mean']) for r_ in ('gc100', 'gcvar', 'gcvar3')]

    def line(x):
      (x0, y0), (x1, y1) = (pts[0], pts[1]) if x <= pts[1][0] else (pts[1], pts[2])
      return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    seeds = sc_['codes'][code]['seeds']
    if sorted(seeds) != sorted(sp_) or len(seeds) != 8:
      raise ValueError(f'{code}: scores and spread of different agents')
    return sum(1 for k_ in seeds if seeds[k_] > line(sp_[k_]))

  def tg_all_grew(code, mark=None):
    """True when the spacing change averaged over all cells (the mean of the four module means; the modules have
    the same number of cells) is positive in every agent of an arm."""
    g = tg_blk('spread', mark)['codes'][code]
    seeds = sorted(g['lat_s_mean_m0']['seeds'])
    return len(seeds) == 8 and all(sum(g['lat_s_mean_m' + str(m)]['seeds'][k_] for m in range(4)) > 0 for k_ in seeds)

  IDEA = {}
  if page_dir and os.path.exists(os.path.join(page_dir, 'figures', 'what_training_changes.json')):
    IDEA = json.load(open(os.path.join(page_dir, 'figures', 'what_training_changes.json')))
  helpers.update(CR=CR, crs=crs, crlead=crlead, crrange=crrange, t_course=t_course, tgt=tgt, tg_above=tg_above, tg_all_grew=tg_all_grew, IDEA=IDEA)

  # ---------------------------------------------------------------- tables for the details page
  LAB = S.get('labels', {})
  F = opt('free_lookaheads.json')

  def lab(code):
    return f'{LAB.get(code, code)} (`{code}`)'

  def pv(x):
    return '–' if x is None or x != x else '< 0.001' if x < 0.001 else f'{x:.3f}' if x < 0.1 else f'{x:.2f}'

  def pm(g, nd=1):
    return f'{n(g["mean"], nd)} ± {n(g["sem"], nd) if g.get("sem") is not None else "–"}'

  def dcell(t, nd=1):
    if t is None or t.get('diff') is None:
      return ['–'] * 4
    cis = '–' if t.get('ci95') is None else f'{sg(t["diff"] - t["ci95"], nd)} to {sg(t["diff"] + t["ci95"], nd)}'
    return [f'{sg(t["diff"], nd)} ± {n(t["sem"], nd) if t.get("sem") is not None else "–"}', cis, pv(t.get('p')),
            f'{t["pos"]} of {t["n"]}']

  def t_codes(room, mark, codes, ref, b=None, score='training score'):
    """One row per code: score, and the paired difference to the reference code."""
    b = b or blk(room, mark)
    holm = {t['a_code']: t.get('p_holm') for t in b.get('named', []) if t.get('b_code') == ref}
    rows = [f'| code | agents | {score} ± SEM | difference to {LAB.get(ref, ref)} ± SEM | 95 % CI | p | p (Holm) | agents higher |',
            '|---|---|---|---|---|---|---|---|']
    for c in codes:
      if c not in b['codes']:
        continue
      g = b['codes'][c]
      d = ['–'] * 4 if c == ref else dcell(b.get('vs', {}).get(ref, {}).get(c))
      rows.append(f'| {lab(c)} | {g["n"]} | {pm(g)} | {d[0]} | {d[1]} | {d[2]} | {pv(holm.get(c)) if c in holm else "–"} | {d[3]} |')
    return '\n'.join(rows)

  def t_named(room, mark, names):
    """One row per comparison 'a - b'."""
    rows = ['| comparison | difference ± SEM | 95 % CI | p | p (Holm) | p (sign flip) | agents higher |', '|---|---|---|---|---|---|---|']
    for nm in names:
      try:
        t = comp(room, mark, nm)
      except KeyError:
        continue
      a, b_ = [x.strip() for x in nm.split(' - ')]
      d = dcell(t)
      rows.append(f'| {LAB.get(a, a)} − {LAB.get(b_, b_)} | {d[0]} | {d[1]} | {d[2]} | {pv(t.get("p_holm")) if "p_holm" in t else "–"} | '
                  f'{pv(t.get("p_flip"))} | {d[3]} |')
    return '\n'.join(rows)

  def t_learned(groups):
    names = dict(lzero='start at 0 cm', lu20='start at 20 cm', lzeroX='control, start at 0 cm', lu20X='control, start at 20 cm')
    rooms = dict(open='open room', door='door room', mix='room mixture, LSTM agents')
    rows = ['| room | start | agents | 40 cm module | 57 cm module | 81 cm module | 115 cm module |', '|---|---|---|---|---|---|---|']
    for g in groups:
      if g not in S['learned']['groups']:
        continue
      v = S['learned']['groups'][g]
      code, room = g.rsplit('_', 1)
      cells = [(f'{n(m_)} ± {n(s_)} cm ({n(100 * f_, 0)} %)' if v['n'] > 1 else f'{n(m_)} cm').replace('-', '−')
               for m_, s_, f_ in zip(v['mean_cm'], v['sem_cm'], v['frac'])]
      rows.append(f'| {rooms[room]} | {names[code]} | {v["n"]} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(rows)

  def t_learned_scores(pairs):
    """Score of the agents with trainable look-aheads against the fixed code they started from (same seeds)."""
    rooms = dict(open='open room', door='door room', mix='room mixture, LSTM agents')
    rows = ['| room | frames | trainable code | score ± SEM | fixed code | difference ± SEM | 95 % CI | agents higher |', '|---|---|---|---|---|---|---|---|']
    for env, mark, code, ref in pairs:
      v = S['learned'].get('scores', {}).get(env, {}).get(str(mark))
      if not v or code not in v['codes'] or ref not in v.get('vs', {}):
        continue
      d = dcell(v['vs'][ref].get(code))
      rows.append(f'| {rooms[env]} | {mark} M | {dict(lzero="start at 0 cm", lu20="start at 20 cm")[code]} | {pm(v["codes"][code])} | '
                  f'{LAB.get(ref, ref)} | {d[0]} | {d[1]} | {d[3]} |')
    return '\n'.join(rows)

  def t_lesions(room, budget, codes):
    ft = S[room].get('final_test', {})
    ft = ft.get(str(budget)) if str(budget) in ft else (ft if 'codes' in ft else None)   # the LSTM block has one budget
    if not ft:
      return '??'
    rows = ['| code | agents | test score ± SEM | predictive cells off, beyond 169 random cells off | look-aheads set to zero | whole code off | goal code off |',
            '|---|---|---|---|---|---|---|']
    for c in codes:
      le = ft['lesions'].get(c)
      if not le or c not in ft['codes']:
        continue
      # stored as points lost; shown as the change of the score (negative = the agent got worse)
      cell = lambda k: '–' if k not in le or le[k].get('diff') is None else f'{sg(-le[k]["diff"])} ± {n(le[k].get("sem"))}'   # noqa: E731
      rows.append(f'| {lab(c)} | {ft["codes"][c]["n"]} | {pm(ft["codes"][c])} | {cell("pgc_specific")} | {cell("pgc_as_gc")} | '
                  f'{cell("no_code")} | {cell("no_goal")} |')
    return '\n'.join(rows)

  def t_search(room, budget, codes):
    """Search and return in the final test, one row per code."""
    T = tests(room, budget)
    rows = ['| code | test score ± SEM | step of the first goal ± SEM | goals per 1000 steps after it ± SEM | the same, goal code off | test score, goal code off |',
            '|---|---|---|---|---|---|']
    for c in codes:
      g = T.get('search', {}).get(c)
      if not g or c not in T['codes']:
        continue
      rows.append(f'| {lab(c)} | {pm(T["codes"][c])} | {pm(g["first_goal"], 0)} | {pm(g["returns"], 2)} | '
                  f'{pm(g["returns_no_goal"], 2) if "returns_no_goal" in g else "–"} | '
                  f'{n(without(room, budget, c)) if "no_goal" in T["lesions"].get(c, {}) else "–"} |')
    return '\n'.join(rows)

  def t_groups(X, rows_, codes, ref, nd=1, unit=''):
    """Rows = measures or room groups of a summary {row: {codes, vs}}, columns = codes, last columns = differences to ref."""
    others = [c for c in codes if c != ref]
    head = '| | ' + ' | '.join(LAB.get(c, c) for c in codes) + ' | ' + ' | '.join(f'{LAB.get(c, c)} − {LAB.get(ref, ref)}' for c in others) + ' |'
    out = [head, '|' + '---|' * (1 + len(codes) + len(others))]
    for key, title in rows_:
      if key not in X:
        continue
      g = X[key]
      sc_ = [f'{n(g["codes"][c]["mean"], nd)}{unit}' if c in g['codes'] else '–' for c in codes]
      df_ = []
      for c in others:
        t = g.get('vs', {}).get(ref, {}).get(c)
        df_.append('–' if not t or t.get('diff') is None else f'{sg(t["diff"], nd)} ± {n(t["sem"], nd)} (p {pv(t.get("p"))})')
      out.append(f'| {title} | ' + ' | '.join(sc_) + ' | ' + ' | '.join(df_) + ' |')
    return '\n'.join(out)

  def t_stats(codes, mark=300):
    """Properties of the codes themselves (data/code_stats.json) beside the training score."""
    C = opt('code_stats.json')
    rows = [f'| code | score after {mark} M frames | similarity of the most alike distant places | '
            'error of a linear readout of position |', '|---|---|---|---|']
    for c in codes:
      if c not in C:
        continue
      g = S['open'].get(str(mark), {}).get('codes', {}).get(c)
      rows.append(f'| {lab(c)} | {pm(g) if g else "–"} | {C[c]["cos_far_p999"]:.2f} | {C[c]["xy_rmse_cm"]:.0f} cm |')
    return '\n'.join(rows)

  def t_free():
    rows = ['| run | room | frames | forward, mean ± SD over cells | sideways, mean ± SD | forward mean per module (40 / 57 / 81 / 115 cm) |', '|---|---|---|---|---|---|']
    for name, v in sorted(F.items()):
      kind = 'control' if name.startswith('cfreeX') else 'trained'
      rows.append(f'| {kind}, agent {name.rsplit("_s", 1)[1]} | {name.split("_")[1]} | {v["frames"] / 1e6:.0f} M | {sg(v["fwd_mean"])} ± {n(v["fwd_sd"])} cm | '
                  f'{sg(v["lat_mean"])} ± {n(v["lat_sd"])} cm | ' + ' / '.join(sg(x) for x in v['fwd_by_module']) + ' cm |')
    return '\n'.join(rows)

  TG_NAME = dict(lgridX='small steps, random direction', lgrid='small steps, trained',
                 lgrid3X='large steps, random direction', lgrid3='large steps, trained')

  def t_tg(mark=None):
    """Block tg, one row per arm: spread within a module at the mark, score, and score against the regular grid."""
    sp, sc_ = tg_blk('spread', mark).get('codes', {}), tg_blk('scores', mark)
    rows = ['| arm | agents | spacing SD (% of spacing) | orientation SD (degrees) | both together (cm at 1 m) | '
            'score ± SEM | score minus regular grid ± SEM | 95 % CI | agents higher |', '|---|---|---|---|---|---|---|---|---|']
    for c_ in TG_ARMS:
      if c_ not in sp or c_ not in sc_.get('codes', {}):
        continue
      d = dcell(sc_.get('vs', {}).get('gc100', {}).get(c_))
      rows.append(f'| {TG_NAME[c_]} (`{c_}`) | {sc_["codes"][c_]["n"]} | {pm(sp[c_]["lat_s_sd"], 2)} | '
                  f'{pm(sp[c_]["lat_o_sd"], 2)} | {pm(sp[c_]["both"], 2)} | {pm(sc_["codes"][c_])} | {d[0]} | {d[1]} | {d[3]} |')
    for ref in ('gc100', 'gcvar', 'gcvar3'):
      if ref in sc_.get('fixed', {}):
        f_ = T['fixed_spread'][ref]
        rows.append(f'| fixed: {lab(ref)} | {sc_["fixed"][ref]["n"]} | {n(f_["s"], 0)} | {n(f_["o"], 0)} | {n(f_["both"], 1)} | '
                    f'{pm(sc_["fixed"][ref])} | – | – | – |')
    return '\n'.join(rows)

  def t_tg_modules(mark=None):
    """Block tg: spread per module (40, 57, 81 and 115 cm spacing) and the share of cells at the limit."""
    sp = tg_blk('spread', mark).get('codes', {})
    rows = ['| arm | spacing SD per module (%) | orientation SD per module (degrees) | cells at the ± 50 % limit |',
            '|---|---|---|---|']
    for c_ in TG_ARMS:
      if c_ in sp:
        g = sp[c_]
        rows.append(f'| {TG_NAME[c_]} | ' + ', '.join(n(g[f'lat_s_sd_m{m}']['mean'], 2) for m in range(4)) + ' | '
                    + ', '.join(n(g[f'lat_o_sd_m{m}']['mean'], 2) for m in range(4)) + ' | '
                    + f'{n(100 * g["lat_s_clamped"]["mean"], 2)} % |')
    return '\n'.join(rows)

  def t_tg_module_means(mark=None):
    """Block tg: the mean spacing change of each module over the agents (mean, 95 % interval, agents with a
    positive change) and the size of its orientation change (module orientations differ from seed to seed, so
    the orientation change has no common direction)."""
    mm = tg_blk('spread', mark).get('module_means', {})
    rows = ['| arm | 40 cm | 57 cm | 81 cm | 115 cm | size of the orientation change per module (degrees) |',
            '|---|---|---|---|---|---|']

    def cell(t):
      if t.get('ci95') is None:
        return '–'
      return f'{sg(t["diff"], 2)} % ({sg(t["diff"] - t["ci95"], 2)} to {sg(t["diff"] + t["ci95"], 2)}), {t["pos"]} of {t["n"]}'
    for c_ in TG_ARMS:
      if c_ in mm:
        rows.append(f'| {TG_NAME[c_]} | ' + ' | '.join(cell(t) for t in mm[c_]['s']) + ' | '
                    + ', '.join(n(g['mean'], 2) for g in mm[c_]['o_abs']) + ' |')
    return '\n'.join(rows)

  def t_tg_spread(mark=None):
    """Block tg: the trained spread against its control, one column per step size. Every entry is a mean over the
    agents with its 95 % interval; the number of agents is added where it is not that of the arm."""
    pr = tg_blk('spread', mark).get('pairs', {})
    arms = [a_ for a_ in ('lgrid', 'lgrid3') if a_ in pr]
    if not arms:
      return ''

    def cell(g, full, signed=False):
      """g: a group mean (mean, sem, n) or a paired difference (diff, ci95, n)."""
      if not g:
        return '–'
      if g.get('sem') is None and g.get('ci95') is None:
        txt = '–'
      elif 'diff' in g:
        txt = f'{sg(g["diff"], 2)} ({sg(g["diff"] - g["ci95"], 2)} to {sg(g["diff"] + g["ci95"], 2)})'
      else:
        txt = f'{n(g["mean"], 2)} ({tg_ci(g)})'
      return txt if g.get('n') == full else f'{txt}, {agents(g.get("n", 0))}'
    rows = ['| | ' + ' | '.join('small steps' if a_ == 'lgrid' else 'large steps' for a_ in arms) + ' |',
            '|---|' + '---|' * len(arms)]

    def add(label, f):
      rows.append(f'| {label} | ' + ' | '.join(cell(f(pr[a_]), pr[a_]['lat_s_sd']['n']) for a_ in arms) + ' |')
    add('spacing SD, trained as a multiple of the control', lambda d: d['lat_s_sd_ratio'])
    add('orientation SD, trained as a multiple of the control', lambda d: d['lat_o_sd_ratio'])
    add('spread beyond chance, spacing (% of spacing)', lambda d: d['beyond_s'])
    add('spread beyond chance, orientation (degrees)', lambda d: d['beyond_o'])
    add('balance of the two, spacing over orientation', lambda d: d['excess_spacing_over_orientation'])
    if all('before' in pr[a_] for a_ in arms):
      back = pr[arms[0]]['before']['mark']
      add(f'spread beyond chance at {back} M frames, spacing (%)', lambda d: d['before']['beyond_s'])
      add(f'spread beyond chance at {back} M frames, orientation (degrees)', lambda d: d['before']['beyond_o'])
      add('rise since then, spacing (%)', lambda d: d['rise_s'])
      add('rise since then, orientation (degrees)', lambda d: d['rise_o'])
    return '\n'.join(rows)

  def t_tg_steps3(mark=None):
    """Block tg: large steps over small steps, per agent (three times the steps, three times the spread?). Mean of
    the per-agent ratios with its 95 % interval; the number of agents is added where some had to be left out
    (the part beyond chance of the small steps was zero)."""
    blk_ = tg_blk('spread', mark)
    s3 = blk_.get('steps3', {})
    if not s3.get('trained') or not s3.get('control'):
      return ''
    full = blk_['codes']['lgrid']['lat_s_sd']['n']

    def gm(g):
      if not g:
        return '–'
      txt = '–' if g.get('sem') is None else f'{n(g["mean"], 2)} ({tg_ci(g)})'
      return txt if g.get('n') == full else f'{txt}, {agents(g.get("n", 0))}'
    rows = ['| large steps over small steps | spacing SD | orientation SD |', '|---|---|---|',
            f'| control | {gm(s3["control"]["lat_s_sd"])} | {gm(s3["control"]["lat_o_sd"])} |',
            f'| trained | {gm(s3["trained"]["lat_s_sd"])} | {gm(s3["trained"]["lat_o_sd"])} |']
    if 'beyond_s' in s3['trained']:
      rows.append(f'| trained, the part beyond chance | {gm(s3["trained"]["beyond_s"])} | {gm(s3["trained"]["beyond_o"])} |')
    return '\n'.join(rows)

  def lc_agents():
    """How many agents per arm have their final network in the per-cell figure, as words for its caption."""
    lc = opt('learned_lattice_cells.json') or {}
    counts = [sum(1 for v in lc.get('runs', {}).values() if v['code'] == c_) for c_ in TG_ARMS]
    if min(counts) == max(counts):
      return f'all {counts[0]} agents of an arm' if counts[0] else 'no final network found'
    return f'{min(counts)} to {max(counts)} agents of an arm'

  def t_tg_pairs(mark=None):
    """Block tg: every paired comparison (first minus second, within seed)."""
    sp, sc_ = tg_blk('spread', mark), tg_blk('scores', mark)
    rows = ['| comparison | first | second | difference ± SEM | 95 % CI | p | agents higher |', '|---|---|---|---|---|---|---|']

    def line(label, t, nd=1):
      d = dcell(t, nd)
      return f'| {label} | {n(t.get("a"), nd)} | {n(t.get("b"), nd)} | {d[0]} | {d[1]} | {d[2]} | {d[3]} |'
    for tr_ in ('lgrid', 'lgrid3'):
      if tr_ in sp.get('pairs', {}):
        step = 'small' if tr_ == 'lgrid' else 'large'
        rows += [line(f'spacing SD (%), {step} steps: trained − control', sp['pairs'][tr_]['lat_s_sd'], 2),
                 line(f'orientation SD (degrees), {step} steps: trained − control', sp['pairs'][tr_]['lat_o_sd'], 2)]
    for tr_ in ('lgrid', 'lgrid3'):
      if tr_ in sc_.get('pairs', {}):
        rows.append(line(f'score, {"small" if tr_ == "lgrid" else "large"} steps: trained − control (named)', sc_['pairs'][tr_]))
    for name, label in (('lgrid - lgrid3X', 'score: trained with small steps − control with large steps'),
                        ('lgrid3 - lgrid', 'score: trained, large − small steps'),
                        ('lgrid3X - lgridX', 'score: control, large − small steps')):
      if name in sc_.get('cross', {}):
        rows.append(line(label, sc_['cross'][name]))
    for ref in ('gc100', 'gcvar', 'gcvar3'):
      for c_ in TG_ARMS:
        if c_ in sc_.get('vs', {}).get(ref, {}):
          rows.append(line(f'score: {TG_NAME[c_]} − {LAB.get(ref, ref)}', sc_['vs'][ref][c_]))
    return '\n'.join(rows)
  helpers.update(t_tg=t_tg, t_tg_modules=t_tg_modules, t_tg_pairs=t_tg_pairs, TG_NAME=TG_NAME,
                 t_tg_module_means=t_tg_module_means, t_tg_spread=t_tg_spread, t_tg_steps3=t_tg_steps3,
                 lc_agents=lc_agents)

  helpers.update(F=F, lab=lab, pv=pv, pm=pm, t_codes=t_codes, t_named=t_named, t_learned=t_learned, t_search=t_search,
                 t_learned_scores=t_learned_scores, t_lesions=t_lesions, t_groups=t_groups, t_free=t_free,
                 t_stats=t_stats, CS=opt('code_stats.json'))
  planned = sum(v for k, v in costs.items() if k in ('oc', 'os', 'dr', 'tr', 'lstm', 'trl'))
  added = sum(v for k, v in costs.items() if k in ('ox', 'dx', 'lx', 'tg'))
  helpers['COST_LINE'] = (f'About USD {planned + added + 12:.0f} of cloud compute at list prices, of USD 600 allowed: '
                          f'USD {planned:.0f} for the planned runs, USD {added:.0f} for the runs added later, and about '
                          f'USD 12 for tests, the controller and data transfer. Spot L4 GPUs, counted by the fleet '
                          f'watcher.') if costs else '??'
  going = []
  for tag in ('ox', 'dx', 'lx', 'tg'):      # an added block whose watcher has not reported the end yet
    log = os.path.join(ROOT, 'runs_codes', tag, 'fleet.remote.log')
    if os.path.exists(os.path.join(ROOT, 'runs_codes', tag, 'plan.json')) and not (
        os.path.exists(log) and re.search(r'VMs finished|BUDGET REACHED', open(log, errors='replace').read())):
      going.append(tag)
  if going and costs:
    helpers['COST_LINE'] += (f' {len(going)} of the added blocks {"is" if len(going) == 1 else "are"} still running, '
                             f'so this is the cost so far.')
  helpers.setdefault('DETAILS_RESULTS', '')

  pages = [(args.dir, 'README'), (args.dir, 'DETAILS')] + ([(page_dir, 'README')] if page_dir else [])
  for folder, tpl in pages:
    src = os.path.join(folder, f'{tpl}.template.md')
    if not os.path.exists(src):
      continue
    text = open(src).read()
    bad = []
    env = dict(helpers, __builtins__={})      # as globals, so that comprehensions inside a placeholder see the helpers

    def block(m):       # <!--IF expr--> ... <!--END-->: the lines are kept only if expr is true
      try:
        keep = eval(m.group(1), env)
      except Exception as e:          # noqa: BLE001
        bad.append(f'IF {m.group(1)!r}: {type(e).__name__}: {e}')
        keep = False
      return m.group(2) if keep else ''
    text = re.sub(r'<!--IF (.+?)-->\n(.*?)<!--END-->\n', block, text, flags=re.S)
    text = re.sub(r'^EDIT_[A-Z0-9_]+\n\n?', '', text, flags=re.M)      # readings not written yet leave no trace

    def sub(m):
      try:
        return str(eval(m.group(1), env))
      except Exception as e:          # noqa: BLE001
        bad.append(f'{m.group(1)!r}: {type(e).__name__}: {e}')
        return '??'
    out = re.sub(r'\{\{(.+?)\}\}', sub, text)
    open(os.path.join(folder, f'{tpl}.md'), 'w').write(out)
    name = f'{tpl}.md' if folder == args.dir else os.path.join(os.path.basename(folder), f'{tpl}.md')
    print(f'{name}: {len(re.findall(r"{{", text))} numbers filled, {len(bad)} failed')
    for b in bad:
      print('   ', b)


if __name__ == '__main__':
  main()
