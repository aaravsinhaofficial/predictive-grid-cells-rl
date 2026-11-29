"""Code variations of code/codes.py: per-cell look-ahead distributions, sideways
look-aheads, within-module spread, lattice deformation, field jitter and
learnable look-ahead vectors."""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from code.codes_var import GridPopulation  # noqa: E402
from code.common import CodeSource, apply_learned_lattice, build_population  # noqa: E402

MEC = dict(pgc_frac=0.33, pgc_shift_dist='tnorm', pgc_shift_dist_args=[0.27, 0.11, 0.02, 0.5])


def states(B=64, seed=0):
  g = torch.Generator().manual_seed(seed)
  pos = (torch.rand(B, 2, generator=g) * 2 - 1) * 1.17
  ang = torch.rand(B, generator=g) * 2 * math.pi
  d = torch.stack([torch.cos(ang), torch.sin(ang)], 1)
  return pos, d


def test_pinned_files_keep_their_exact_text():
  # Earlier studies pin these two files by SHA-256 (e.g. docs/research/heading_confirmation_sources.json).
  # The code variations therefore live in code/codes_var.py and scripts/codes/launch.py.
  import hashlib
  import json
  root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  pinned = json.load(open(os.path.join(root, 'docs', 'research', 'heading_confirmation_sources.json')))['sources']
  sha = lambda p: hashlib.sha256(open(os.path.join(root, p), 'rb').read()).hexdigest()   # noqa: E731
  assert sha('code/codes.py') == pinned['code/codes.py']
  assert sha('scripts/launch_matrix.py') == 'ee775d6ea9e529c2334fd5ba00b3895894fad33559c5d849609a8664732b4f70'


@pytest.mark.parametrize('kw', [dict(pgc_frac=0.0), dict(pgc_frac=0.33), dict(pgc_frac=0.33, pgc_shift=0.1),
                                dict(pgc_frac=1.0), dict(pgc_frac=0.5, n_modules=1, spacing_min=0.81)])
def test_no_variation_is_bit_identical_to_the_pinned_module(kw):
  from code.codes import GridPopulation as Original
  pos, d = states(256, seed=3)
  for seed in (1, 5):
    a, b = Original(seed=seed, **kw), GridPopulation(seed=seed, **kw)
    assert torch.equal(a.activity(pos, dir=d), b.activity(pos, dir=d))
    assert np.array_equal(a.is_pgc.cpu().numpy(), b.is_pgc.cpu().numpy())


def test_defaults_are_the_original_population():
  # Fingerprints recorded from the population before the variations existed
  # (activity compared bit for bit at the time).
  assert GridPopulation(seed=1, pgc_frac=0.33).lattice_hash() == 'f76ba20987b9c5f2'
  p = GridPopulation(seed=3, pgc_frac=0.33)
  assert not p.has_lat and not p.has_warp and not p.learned_shift
  assert np.allclose(p.deform, np.eye(2))


def test_shift_distributions_keep_the_cells_and_change_only_the_shifts():
  base = GridPopulation(seed=4, pgc_frac=0.33)
  for kw in (MEC,
             dict(pgc_frac=0.33, pgc_shift_dist='unif', pgc_shift_dist_args=[0.0, 0.4]),
             dict(pgc_frac=0.33, pgc_shift_dist='set', pgc_shift_dist_args=[0.1, 0.3]),
             dict(pgc_frac=0.33, pgc_shift_dist='emp', pgc_shift_dist_args=[0.05, 0.1, 0.2])):
    p = GridPopulation(seed=4, **kw)
    assert np.array_equal(p.pgc_idx, base.pgc_idx)
    assert torch.equal(p.K, base.K) and torch.equal(p.phi, base.phi)
    s = p.shift.numpy()
    assert np.all(s[p.gc_idx] == 0) and np.all(s[p.pgc_idx] > 0)
  lam = base.spacings[base.module]
  p = GridPopulation(seed=4, **MEC)
  f = p.shift.numpy()[p.pgc_idx] / lam[p.pgc_idx]
  assert f.min() >= 0.02 - 1e-6 and f.max() <= 0.5 + 1e-6
  assert abs(f.mean() - 0.27) < 0.03 and abs(f.std() - 0.11) < 0.03
  p = GridPopulation(seed=4, pgc_frac=0.33, pgc_shift_dist='unif', pgc_shift_dist_args=[0.0, 0.4])
  s = p.shift.numpy()[p.pgc_idx]
  assert s.max() <= 0.4 and abs(s.mean() - 0.2) < 0.03
  p = GridPopulation(seed=4, pgc_frac=0.33, pgc_shift_dist='set', pgc_shift_dist_args=[0.1, 0.3])
  for m in range(4):
    s = p.shift.numpy()[(p.module == m) & p._np['is_pgc']]
    assert abs(int(np.isclose(s, 0.1).sum()) - int(np.isclose(s, 0.3).sum())) <= 1
  p = GridPopulation(seed=4, pgc_frac=0.33, pgc_shift_dist='emp', pgc_shift_dist_args=[0.05, 0.1, 0.2])
  f = p.shift.numpy()[p.pgc_idx] / lam[p.pgc_idx]
  assert set(np.round(f, 4)) <= {0.05, 0.1, 0.2}


def test_ten_percent_rule_gives_the_four_distances():
  p = GridPopulation(seed=1, pgc_frac=0.33, pgc_shift_rule='spacing', pgc_shift_frac=0.10)
  d = p.describe()['pgc_shift_m_per_module']
  assert np.allclose(np.array(d) * 100, [4.0, 5.68, 8.07, 11.45], atol=0.01)


def test_sideways_and_backward_look_aheads():
  pos, d = states()
  grid = GridPopulation(seed=2, pgc_frac=0.0)
  left = torch.stack([-d[:, 1], d[:, 0]], 1)
  side = GridPopulation(seed=2, pgc_frac=0.33, pgc_shift_angle=90.0)
  a = side.activity(pos, dir=d)
  ref = grid.activity(pos + 0.20 * left)
  assert torch.allclose(a[:, side.pgc_idx], ref[:, side.pgc_idx], atol=1e-5)
  assert torch.allclose(a[:, side.gc_idx], grid.activity(pos)[:, side.gc_idx], atol=1e-6)
  back = GridPopulation(seed=2, pgc_frac=0.33, pgc_shift_angle=180.0)
  retro = GridPopulation(seed=2, pgc_frac=0.33, pgc_shift=-0.20)
  assert torch.allclose(back.activity(pos, dir=d), retro.activity(pos, dir=d), atol=1e-5)
  # de-shifting probe removes the sideways shift too
  assert torch.allclose(side.activity(pos, dir=d, shift_scale=0.0), grid.activity(pos), atol=1e-6)


def test_within_module_spread():
  base = GridPopulation(seed=5, **MEC)
  p = GridPopulation(seed=5, spacing_sd=0.05, orient_sd_deg=2.0, **MEC)
  assert torch.equal(p.shift, base.shift)                   # look-aheads are untouched
  lam_m = base.spacings[base.module]
  rel = p.cell_spacing / lam_m - 1.0
  assert abs(rel.std() - 0.05) < 0.006 and abs(rel.mean()) < 0.006
  dth = np.degrees(p.cell_orientation - base.orientation[base.module])
  assert abs(dth.std() - 2.0) < 0.25
  # every cell is still periodic over its own lattice
  pos, d = states(32)
  th, lam = p.cell_orientation, p.cell_spacing
  a1 = torch.tensor(lam[:, None] * np.stack([np.cos(th + np.pi / 6), np.sin(th + np.pi / 6)], -1),
                    dtype=torch.float32)
  r0 = p.activity(pos, dir=d, shift_scale=0.0)
  for n in (0, 77, 300, 511):
    r1 = p.activity(pos + a1[n][None], dir=d, shift_scale=0.0)
    assert torch.allclose(r0[:, n], r1[:, n], atol=2e-4)
  # the same spread is drawn whatever the PGC arrangement
  g = GridPopulation(seed=5, pgc_frac=0.0, spacing_sd=0.05, orient_sd_deg=2.0)
  assert torch.equal(g.K, p.K) and torch.equal(g.phi, p.phi)


def test_ellipticity_and_shear():
  base = GridPopulation(seed=6, pgc_frac=0.0)
  p = GridPopulation(seed=6, pgc_frac=0.0, lattice_ellip=1.3)
  for m in range(4):
    sv = np.linalg.svd(p.deform[m], compute_uv=False)
    assert abs(sv[0] / sv[1] - 1.3) < 1e-9 and abs(sv[0] * sv[1] - 1.0) < 1e-9
  # periodic over the deformed lattice vectors, not over the original ones
  pos, d = states(48)
  n = 9
  m = base.module[n]
  lam, th = base.spacings[m], base.orientation[m]
  a1 = lam * np.array([np.cos(th + np.pi / 6), np.sin(th + np.pi / 6)])
  a1d = torch.tensor(p.deform[m] @ a1, dtype=torch.float32)
  r0 = p.activity(pos)[:, n]
  assert torch.allclose(r0, p.activity(pos + a1d[None])[:, n], atol=2e-4)
  assert not torch.allclose(r0, p.activity(pos + torch.tensor(a1, dtype=torch.float32)[None])[:, n], atol=1e-2)
  # the deformed map is the original map read at D^-1 x
  Dinv = torch.tensor(np.linalg.inv(p.deform[m]), dtype=torch.float32)
  assert torch.allclose(r0, base.activity(pos @ Dinv.T)[:, n], atol=2e-4)
  s = GridPopulation(seed=6, pgc_frac=0.0, lattice_shear=0.1)
  for m in range(4):
    D = s.deform[m]
    assert abs(abs(D[0, 1]) + abs(D[1, 0]) - 0.1) < 1e-9 and np.allclose(np.diag(D), 1.0)


def test_field_jitter_moves_fields_by_the_stated_amount():
  base = GridPopulation(seed=7, pgc_frac=0.0)
  p = GridPopulation(seed=7, pgc_frac=0.0, field_jitter=0.06)
  g = torch.Generator().manual_seed(1)
  pos = (torch.rand(4000, 2, generator=g) * 2 - 1) * 1.25
  x = pos[:, None, :].expand(-1, p.n_cells, -1)
  ph = torch.einsum('bnd,nkd->bnk', x, p.warp_Q) + p.warp_psi[None]
  W = torch.einsum('bnk,nkd->bnd', torch.sin(ph), p.warp_A)
  rms = W.pow(2).sum(-1).mean(0).sqrt().numpy()             # per cell
  lam = base.spacings[base.module]
  # per cell the RMS inside the room scatters (a coarse cell's warp has about one
  # wavelength in the room); over cells it averages to the stated value
  assert np.all(np.abs(rms / lam - 0.06) < 0.035)
  assert abs(float(np.mean(rms / lam)) - 0.06) < 0.004
  fine = base.module == 0
  assert np.all(np.abs(rms[fine] / lam[fine] - 0.06) < 0.02)
  a, b = p.activity(pos[:200]), base.activity(pos[:200])
  assert a.min() >= 0 and a.max() <= 1 and not torch.allclose(a, b, atol=1e-2)
  # jitter composes with look-aheads: the warped map is read at the look-ahead point
  q = GridPopulation(seed=7, pgc_frac=0.33, field_jitter=0.06)
  pos2, d2 = states(40)
  assert torch.allclose(q.activity(pos2, dir=d2)[:, q.pgc_idx],
                        p.activity(pos2 + 0.2 * d2)[:, q.pgc_idx], atol=1e-5)


def test_variations_draw_from_independent_streams():
  a = GridPopulation(seed=8, **MEC)
  b = GridPopulation(seed=8, field_jitter=0.05, lattice_ellip=1.2, spacing_sd=0.03, orient_sd_deg=1.0, **MEC)
  assert torch.equal(a.shift, b.shift) and np.array_equal(a.pgc_idx, b.pgc_idx)
  c = GridPopulation(seed=8, pgc_frac=0.0, field_jitter=0.05)
  assert torch.equal(c.warp_A, b.warp_A) is False        # amplitude scales with the cell's own spacing
  d = GridPopulation(seed=8, pgc_frac=0.33, field_jitter=0.05)
  assert torch.equal(c.warp_A, d.warp_A) and torch.equal(c.warp_Q, d.warp_Q)
  assert a.lattice_hash() != b.lattice_hash() != c.lattice_hash()


def test_learnable_shift_matches_stored_shift_and_has_correct_gradient():
  pos, d = states(16)
  p = GridPopulation(seed=9, pgc_frac=0.33, pgc_shift_angle=30.0)
  sh = torch.stack([p.shift, p.shift_lat], 1).clone().double().requires_grad_(True)
  assert torch.allclose(p.activity(pos, dir=d), p.activity(pos, dir=d, shift=sh.float()), atol=1e-6)
  g = GridPopulation(seed=9, pgc_frac=0.0)
  s0 = torch.zeros(g.n_cells, 2, requires_grad=True)
  out = g.activity(pos, dir=d, shift=s0)
  assert torch.allclose(out, g.activity(pos), atol=1e-6)
  w = torch.randn(out.shape, generator=torch.Generator().manual_seed(0))
  (out * w).sum().backward()
  eps, n = 1e-3, 123
  for j in (0, 1):
    sp, sm = torch.zeros(g.n_cells, 2), torch.zeros(g.n_cells, 2)
    sp[n, j], sm[n, j] = eps, -eps
    fd = ((g.activity(pos, dir=d, shift=sp) * w).sum() - (g.activity(pos, dir=d, shift=sm) * w).sum()) / (2 * eps)
    assert abs(float(fd) - float(s0.grad[n, j])) < 2e-2 * max(1.0, abs(float(fd)))
  g.set_shift(torch.full((g.n_cells,), 0.1))
  assert torch.allclose(g.activity(pos, dir=d), GridPopulation(seed=9, pgc_frac=1.0, pgc_shift=0.1).activity(pos, dir=d),
                        atol=1e-5)


def spread_draws(seed, n, spacing_sd, orient_sd_deg):
  """The (s, o) of the fixed spread code of a seed (stream [seed, 202] of GridPopulation)."""
  z = np.random.default_rng([seed, 202]).normal(0.0, 1.0, (n, 2))
  return torch.tensor(np.stack([np.clip(1.0 + spacing_sd * z[:, 0], 0.5, 1.5) - 1.0,
                                np.radians(orient_sd_deg) * z[:, 1]], 1), dtype=torch.float32)


def test_learnable_lattice_is_the_spread_family_and_has_correct_gradient():
  pos, d = states(32)
  g = GridPopulation(seed=4, pgc_frac=0.0)
  # zero change is the population as built, bit for bit
  z0 = torch.zeros(g.n_cells, 2, requires_grad=True)
  out = g.activity(pos, lattice=z0)
  assert torch.equal(out, g.activity(pos))
  # the changes of a fixed spread code give the cells of that code (same phases)
  for sd, deg in ((0.06, 1.0), (0.18, 3.0)):
    lat = spread_draws(4, g.n_cells, sd, deg)
    fixed = GridPopulation(seed=4, pgc_frac=0.0, spacing_sd=sd, orient_sd_deg=deg)
    assert torch.allclose(g.activity(pos, lattice=lat), fixed.activity(pos), atol=2e-4)
    assert not torch.allclose(g.activity(pos, lattice=lat), g.activity(pos), atol=2e-2)
  # ... also for predictive cells: the look-ahead stays in metres, the map is scaled and rotated
  lat = spread_draws(4, g.n_cells, 0.06, 1.0)
  p = GridPopulation(seed=4, pgc_frac=0.33)
  assert torch.allclose(p.activity(pos, dir=d, lattice=lat),
                        GridPopulation(seed=4, pgc_frac=0.33, spacing_sd=0.06, orient_sd_deg=1.0).activity(pos, dir=d),
                        atol=2e-4)
  # stored changes are read like passed ones, and None restores the cells as built
  g.set_lattice(lat)
  assert torch.equal(g.activity(pos), g.activity(pos, lattice=lat))
  g.set_lattice(None)
  assert torch.equal(g.activity(pos), out.detach())
  # one cell: a larger spacing moves its fields away from the centre, an orientation change turns them
  n, lam = 8, float(g.spacings[g.module[8]])
  peak = g.phi[n][None]                                    # a firing-field centre of cell n
  one = torch.zeros(g.n_cells, 2)
  one[n] = torch.tensor([0.10, 0.30])
  rot = torch.tensor([[math.cos(0.30), -math.sin(0.30)], [math.sin(0.30), math.cos(0.30)]])
  moved = 1.10 * peak @ rot.T
  assert float(g.activity(moved, lattice=one)[0, n]) > 0.999 and float(g.activity(peak)[0, n]) > 0.999
  assert float((g.activity(pos, lattice=one) - g.activity(pos)).abs()[:, torch.arange(g.n_cells) != n].max()) == 0.0
  # gradient against finite differences
  w = torch.randn(out.shape, generator=torch.Generator().manual_seed(0))
  (out * w).sum().backward()
  eps = 1e-3
  for n in (5, 123, 400):
    for j in (0, 1):
      lp, lm = torch.zeros(g.n_cells, 2), torch.zeros(g.n_cells, 2)
      lp[n, j], lm[n, j] = eps, -eps
      fd = ((g.activity(pos, lattice=lp) * w).sum() - (g.activity(pos, lattice=lm) * w).sum()) / (2 * eps)
      assert abs(float(fd) - float(z0.grad[n, j])) < 2e-2 * max(1.0, abs(float(fd)))


def test_code_source_and_checkpoints_carry_the_learned_lattice():
  cfg = dict(n_cells=512, n_modules=4, spacing_min=0.4, spacing_ratio=1.42, pgc_frac=0.0, pgc_shift=0.2,
             pgc_shift_mode='space', pgc_tau=0.5, pgc_shift_jitter=0.0, sharpness=2.0, code_seed=3,
             code_mode='full', arena_half=1.25, v_max=0.35)
  pop = build_population(cfg, 'cpu')
  src = CodeSource(cfg, pop, 'cpu')
  pos, d = states(8)
  lat = (0.05 * torch.randn(512, 2, generator=torch.Generator().manual_seed(1))).requires_grad_(True)
  a, g = src(pos, d, d * 0.3, lattice=lat), src.goal(pos, d, d * 0.3, lattice=lat)
  (a.sum() + g.sum()).backward()
  assert lat.grad.abs().sum() > 0 and not torch.allclose(a, src(pos, d, d * 0.3), atol=1e-3)
  # a checkpoint ('lattice') or a resume state ('lat_param') sets the population
  for key in ('lattice', 'lat_param'):
    pop2 = apply_learned_lattice(build_population(cfg, 'cpu'), dict(cfg, learn_lattice=1), {key: lat.detach()})
    assert torch.allclose(CodeSource(cfg, pop2, 'cpu')(pos, d, d * 0.3), a.detach(), atol=1e-6)
  # a run that trained them is never tested with the cells as built
  with pytest.raises(SystemExit):
    apply_learned_lattice(build_population(cfg, 'cpu'), dict(cfg, learn_lattice=1), {}, 'run')
  assert apply_learned_lattice(build_population(cfg, 'cpu'), cfg, {}).lattice is None


def test_training_with_a_learnable_lattice_moves_it_saves_it_and_resumes(tmp_path):
  """Three short runs on the CPU: trained, sign-scrambled, and the trained one interrupted and resumed."""
  import json
  from code import evaluate, train
  # a large goal zone and a forward bias, so that goals are found in these few steps and the remembered goal
  # code (its stored state, its recomputation in the update, its re-reading after the step) is exercised
  base = ['--cond', 'gc100', '--policy', 'ff', '--vision', 'heading_only', '--seed', '1', '--n_envs', '4',
          '--rollout', '20', '--episode_len', '60', '--device', 'cpu', '--encoder_norm', 'layernorm',
          '--lr', '3e-4', '--rms_eps', '1e-5', '--log_every', '2', '--resume_every', '4',
          '--goal_radius', '1.2', '--forward_bias', '3.0',
          '--learn_lattice', '1', '--lattice_lr', '1e-3']
  per_update = 4 * 20 * 4
  a = str(tmp_path / 'a')
  train.main(base + ['--out', a, '--frames', str(12 * per_update)])
  ck = torch.load(os.path.join(a, 'ckpt_final.pt'), map_location='cpu')
  lat = ck['lattice']
  assert lat.shape == (512, 2) and float(lat.abs().max()) > 1e-3 and float(lat[:, 0].abs().max()) <= 0.5
  rows = [json.loads(line) for line in open(os.path.join(a, 'metrics.jsonl'))]
  assert all(r['recode_err'] < 1e-5 for r in rows) and rows[-1]['lat_s_sd'] > 0 and rows[-1]['lat_o_sd'] > 0
  assert rows[-1]['lat_s_grad_norm'] > 0 and rows[-1]['lat_o_grad_norm'] > 0
  with open(os.path.join(a, 'episodes.csv')) as f:      # goals were reached, so the goal code was in use
    assert sum(int(line.split(',')[4]) for line in list(f)[1:]) > 0
  # very large steps: the spacing change stops at +-0.5 and the run stays consistent
  e = str(tmp_path / 'e')
  train.main([x if x != '1e-3' else '0.05' for x in base] + ['--out', e, '--frames', str(6 * per_update)])
  lat_e = torch.load(os.path.join(e, 'ckpt_final.pt'), map_location='cpu')['lattice']
  rows_e = [json.loads(line) for line in open(os.path.join(e, 'metrics.jsonl'))]
  assert float(lat_e[:, 0].abs().max()) == 0.5 and rows_e[-1]['lat_s_clamped'] > 0
  assert all(r['recode_err'] < 1e-5 for r in rows_e)
  # without a code there is nothing to train
  with pytest.raises(SystemExit):
    train.main(['--cond', 'none', '--learn_lattice', '1', '--out', str(tmp_path / 'n'), '--frames', '320',
                '--n_envs', '4', '--rollout', '20', '--device', 'cpu'])
  # an interrupted run goes on from the stored numbers (a resumed run restarts its episodes, so it is not the
  # same run step for step): one more update moves every number by at most lr / sqrt(1 - alpha) = 10 lr
  st = torch.load(os.path.join(a, 'resume.pt'), map_location='cpu')
  assert torch.equal(st['lat_param'], lat) and len(st['opt']['param_groups']) == 2
  train.main(base + ['--out', a, '--frames', str(13 * per_update), '--resume'])
  lat13 = torch.load(os.path.join(a, 'ckpt_final.pt'), map_location='cpu')['lattice']
  assert float((lat13 - lat).abs().max()) <= 10 * 1e-3 + 1e-6 < float(lat.abs().max()) / 2
  assert not torch.equal(lat13, lat)
  # ... and with the optimizer's stored statistics: a freshly started RMSProp would move every number by
  # about 10 lr in its first update (median 9.5e-3 here), the restored one moves the typical number far less
  assert float((lat13 - lat).abs().median()) < 3e-3
  # the noise control takes steps of the same size in other directions
  c = str(tmp_path / 'c')
  train.main(base + ['--out', c, '--frames', str(12 * per_update), '--lattice_scramble', '1'])
  lat_c = torch.load(os.path.join(c, 'ckpt_final.pt'), map_location='cpu')['lattice']
  assert not torch.allclose(lat_c, lat, atol=1e-4) and float(lat_c.abs().max()) > 1e-3
  # the final test reads the trained cells
  evaluate.main(['--run', a, '--episodes', '4', '--n_envs', '4', '--device', 'cpu'])
  assert os.path.exists(os.path.join(a, 'eval', 'intact@' + str(13 * per_update) + 'f_4ep.json'))
  # an old run cannot be resumed with the option switched on
  cfg = json.load(open(os.path.join(a, 'config.json')))
  old = {k: v for k, v in cfg.items() if not k.startswith(('learn_lattice', 'lattice_lr', 'lattice_scramble'))}
  json.dump(old, open(os.path.join(a, 'config.json'), 'w'))
  with pytest.raises(SystemExit):
    train.check_resume_config(cfg, os.path.join(a, 'config.json'))


def test_code_source_passes_learnable_shift_and_cfg_builds_variants():
  cfg = dict(n_cells=512, n_modules=4, spacing_min=0.4, spacing_ratio=1.42, pgc_frac=0.33, pgc_shift=0.2,
             pgc_shift_mode='space', pgc_tau=0.5, pgc_shift_jitter=0.0, sharpness=2.0, code_seed=3,
             code_mode='full', arena_half=1.25, v_max=0.35, pgc_shift_dist='tnorm',
             pgc_shift_dist_args='0.27,0.11,0.02,0.5', spacing_sd=0.03, orient_sd_deg=1.0,
             lattice_ellip=1.15, field_jitter=0.04, pgc_shift_angle=0.0)
  pop = build_population(cfg, 'cpu')
  assert pop.describe()['pgc_shift_dist'] == 'tnorm' and pop.has_warp
  src = CodeSource(cfg, pop, 'cpu')
  pos, d = states(8)
  sh = torch.stack([pop.shift, pop.shift_lat], 1).clone().requires_grad_(True)
  a = src(pos, d, d * 0.3, shift=sh)
  assert torch.allclose(a, src(pos, d, d * 0.3), atol=1e-6)
  g = src.goal(pos, d, d * 0.3, shift=sh)
  (a.sum() + g.sum()).backward()
  assert sh.grad.abs().sum() > 0
  old = {k: v for k, v in cfg.items() if not k.startswith(('pgc_shift_dist', 'spacing_sd', 'orient', 'lattice', 'field'))}
  assert build_population(old, 'cpu').lattice_hash() == GridPopulation(seed=3, pgc_frac=0.33).lattice_hash()


def test_alternating_left_right_look_ahead_and_recorded_fractions():
  pos, d = states()
  p = GridPopulation(seed=2, pgc_frac=0.33, pgc_shift_angle=30.0, pgc_shift_angle_alt=True)
  lat = p.shift_lat.numpy()[p.pgc_idx]
  assert abs(int((lat > 0).sum()) - int((lat < 0).sum())) <= 4
  assert np.allclose(np.abs(lat), 0.2 * math.sin(math.radians(30)), atol=1e-6)
  assert np.allclose(p.shift.numpy()[p.pgc_idx], 0.2 * math.cos(math.radians(30)), atol=1e-6)
  from code.codes_data import GARDNER_SHIFT_FRAC
  assert len(GARDNER_SHIFT_FRAC) == 108 and abs(np.mean(GARDNER_SHIFT_FRAC) - 0.0954) < 1e-3
  cfg = dict(n_cells=512, n_modules=4, spacing_min=0.4, spacing_ratio=1.42, pgc_frac=0.33, pgc_shift=0.2,
             pgc_shift_mode='space', pgc_tau=0.5, pgc_shift_jitter=0.0, sharpness=2.0, code_seed=3,
             pgc_shift_dist='gardner_frac')
  g = build_population(cfg, 'cpu')
  f = g.shift.numpy()[g.pgc_idx] / g.spacings[g.module][g.pgc_idx]
  assert set(np.round(f, 4)) <= set(np.round(GARDNER_SHIFT_FRAC, 4)) and abs(f.mean() - 0.095) < 0.02
  # 'gardner': the recorded shifts in centimetres as they are, the same in every module
  from code.codes_data import GARDNER_SHIFT_M
  g = build_population(dict(cfg, pgc_shift_dist='gardner'), 'cpu')
  d = g.shift.numpy()[g.pgc_idx]
  cm = lambda v: set(np.round(np.asarray(v, dtype=np.float64) * 100).astype(int))
  assert cm(d) <= cm(GARDNER_SHIFT_M) and abs(d.mean() - 0.083) < 0.015
  assert abs(np.mean(GARDNER_SHIFT_M) - 0.0833) < 1e-3 and np.median(GARDNER_SHIFT_M) == 0.06


def test_old_run_cannot_be_resumed_with_a_variation_switched_on(tmp_path):
  import json
  from code.train import check_resume_config
  cfg = dict(cond='pgc33', pgc_frac=0.33, code_mode='full', code_seed=1, n_cells=512, n_modules=4,
             spacing_min=0.4, spacing_ratio=1.42, pgc_shift=0.2, pgc_shift_mode='space', pgc_tau=0.5,
             pgc_shift_jitter=0.0, sharpness=2.0, seed=1, out=str(tmp_path))
  stored = {k: v for k, v in cfg.items() if k != 'out'}      # an old config: no variation keys
  json.dump(stored, open(tmp_path / 'config.json', 'w'))
  check_resume_config(dict(cfg), str(tmp_path / 'config.json'))            # unchanged: accepted
  for k, v in (('field_jitter', 0.06), ('spacing_sd', 0.06), ('lattice_shear', 0.13), ('learn_shift', 1),
               ('pgc_shift_angle', 90.0), ('learn_lattice', 1)):
    with pytest.raises(SystemExit):
      check_resume_config(dict(cfg, **{k: v}), str(tmp_path / 'config.json'))


def test_analysis_keeps_the_final_tests_of_both_budgets_of_a_continued_run(tmp_path):
  """A run trained to 300 M in one block and continued to 600 M in another has final tests at both budgets."""
  import json
  from scripts.codes import analyse
  M = analyse.M

  def block(tag, budget, frames, tests):
    d = tmp_path / tag / 'gcvar_open_ffb_s1'
    (d / 'eval').mkdir(parents=True)
    json.dump(dict(frames=budget), open(d / 'config.json', 'w'))
    with open(d / 'episodes.csv', 'w') as f:
      f.write('frames,env,steps,reward\n' + ''.join(f'{x},0,2700,{10.0 * (x > 300 * M) + 20.0}\n' for x in frames))
    for trained, score in tests:
      json.dump(dict(mean_score=score, frames=trained), open(d / 'eval' / 'intact.json', 'w'))

  block('os', 300 * M, range(M, 300 * M + 1, M), [(300 * M, 21.0)])
  block('ox', 600 * M, range(M, 600 * M + 1, M), [(600 * M, 31.0)])
  r = analyse.load(['os', 'ox'], str(tmp_path))['gcvar_open_ffb_s1']
  assert r['tag'] == 'ox' and r['first_tag'] == 'os' and r['frames_done'] == 600 * M
  assert {b: e['intact']['score'] for b, e in r['evals_at'].items()} == {300: 21.0, 600: 31.0}
  assert analyse.window(r['fr'], r['ret'], 275 * M, 300 * M)[0] == 20.0
  assert analyse.window(r['fr'], r['ret'], 575 * M, 600 * M)[0] == 30.0
  # while the continued run has no test of its own yet, the first block's test stays the only one
  (tmp_path / 'ox' / 'gcvar_open_ffb_s1' / 'eval' / 'intact.json').unlink()
  r = analyse.load(['os', 'ox'], str(tmp_path))['gcvar_open_ffb_s1']
  assert list(r['evals_at']) == [300]


def test_page_figure_draws_the_fields_where_the_code_puts_them():
  # Figure 1 of results/trainable_grid/README.md draws the firing fields of single cells with lattice_points().
  # They must be the maxima of the cell's map, before and after a spacing and an orientation change.
  from scripts.codes.figures import lattice_points
  g = GridPopulation(seed=1, pgc_frac=0.0)
  n = 6                                                     # a cell of the 81 cm module
  lam, th = float(g.spacings[g.module[n]]), float(g.orientation[g.module[n]])
  for s, o in ((0.0, 0.0), (0.16, math.radians(-6.8)), (-0.2, math.radians(11.0))):
    lat = torch.zeros(g.n_cells, 2)
    lat[n] = torch.tensor([s, o])
    pts = lattice_points(lam, th, origin=g._np['phi'][n], scale=1.0 + s, turn=o)
    assert len(pts) >= 6
    r = g.activity(torch.tensor(pts, dtype=torch.float32), lattice=lat)[:, n]
    assert float(r.min()) > 0.999
