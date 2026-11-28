"""Final tests that a stopped spot VM left empty are run again here from the saved final network.

A spot VM can be switched off while a test result is being written. The file then exists but is empty, and
the VM's scheduler does not run that test again after the restart. This script finds such files in the
collected runs of VMs that have finished (runs_codes/<block>/<run>/eval/<probe>.json: empty, unreadable, or
from a network that was not trained for the whole budget), fetches the run's final network from the bucket
(through the controller VM if the bucket cannot be read from here) and runs the same test (code/evaluate.py,
200 episodes, the same test seed).

  python -m scripts.codes.fill_tests              # list what is missing
  python -m scripts.codes.fill_tests --run        # run the missing tests; record them in data/refilled_tests.json
"""
import argparse
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, 'runs_codes')
BUCKET = 'gs://connectome-ai-research-popcode/codes'
GSUTIL = os.path.expanduser('~/google-cloud-sdk/bin/gsutil')
M = 1_000_000


def state(path, budget):
  """'ok' | 'missing' | 'empty' | 'earlier network'"""
  if not os.path.exists(path):
    return 'missing'
  try:
    j = json.load(open(path))
  except ValueError:
    return 'empty'
  return 'ok' if j.get('frames') is None or j['frames'] >= budget - 1.5 * M else 'earlier network'


def finished_vms(tag):
  """Only a VM that has finished will never run the test itself. Its DONE marker is in the bucket, and in the
  local copy of the bucket that a collect leaves in runs_codes/<block>/_bucket (used when the bucket cannot be
  read from here, for example after the gcloud login has expired)."""
  local = {os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(BASE, tag, '_bucket', '*', 'DONE'))}
  ls = subprocess.run(f'{GSUTIL} ls "{BUCKET}/{tag}/runs/*/DONE"', shell=True, capture_output=True, text=True,
                      stdin=subprocess.DEVNULL)
  if ls.returncode == 0:
    return local | {u.split('/')[-2] for u in ls.stdout.split()}
  if 'matched no objects' not in ls.stderr:
    print(f'note: the bucket cannot be read from here. Block {tag}: checking the {len(local)} VMs that were '
          f'finished at the last collect')
  return local


def fetch(url, dest):
  """Copy one file from the bucket: directly, or through the controller VM when the bucket cannot be read from here."""
  if subprocess.run([GSUTIL, '-q', 'cp', url, dest], capture_output=True, stdin=subprocess.DEVNULL).returncode == 0:
    return True
  ip_file = os.path.join(BASE, '_controller', 'ip.txt')
  if not os.path.exists(ip_file):
    return False
  key = os.path.join(ROOT, 'runs_room', '.ssh', 'room_fleet')
  ssh = (f'ssh -i {key} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=30 '
         f'-o LogLevel=ERROR roomops@{open(ip_file).read().strip()}')
  r = subprocess.run(f"set -o pipefail; {ssh} 'sudo gsutil cat {url}' > {dest}.part && mv {dest}.part {dest}",
                     shell=True, executable='/bin/bash', stdin=subprocess.DEVNULL, capture_output=True)
  if r.returncode != 0 and os.path.exists(dest + '.part'):
    os.remove(dest + '.part')
  return r.returncode == 0


def find(tags):
  holes = []
  for tag in tags:
    plan_path = os.path.join(BASE, tag, 'plan.json')
    probes_path = os.path.join(BASE, tag, 'probes.txt')
    if not (os.path.exists(plan_path) and os.path.exists(probes_path)):
      continue
    plan = json.load(open(plan_path))
    vm_of = {r: vm for vm, v in plan.items() for r in v['runs']}
    done_vms = finished_vms(tag)
    probes = open(probes_path).read().strip().split(',')
    for cfg_path in sorted(glob.glob(os.path.join(BASE, tag, '*', 'config.json'))):
      d = os.path.dirname(cfg_path)
      run = os.path.basename(d)
      if vm_of.get(run) not in done_vms:
        continue
      budget = int(json.load(open(cfg_path)).get('frames', 0))
      st = {p: state(os.path.join(d, 'eval', f'{p}.json'), budget) for p in probes}
      if all(s == 'ok' for s in st.values()) or all(s == 'missing' for s in st.values()):
        continue          # complete, or not tested yet (still training)
      holes.append(dict(tag=tag, run=run, dir=d, vm=vm_of[run], budget=budget,
                        probes={p: s for p, s in st.items() if s != 'ok'}))
  return holes


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--tags', default='oc,os,dr,tr,lstm,trl,ox,dx,lx,tg')
  ap.add_argument('--run', action='store_true')
  ap.add_argument('--python', default=sys.executable)
  args = ap.parse_args()
  holes = find(args.tags.split(','))
  for h in holes:
    print(f'{h["tag"]}/{h["run"]} ({h["budget"] // M} M): ' + ', '.join(f'{p} {s}' for p, s in h['probes'].items()))
  print(f'{len(holes)} runs with incomplete final tests')
  if not args.run or not holes:
    return
  import torch
  rec_path = os.path.join(ROOT, 'results', 'code_variations', 'data', 'refilled_tests.json')
  rec = json.load(open(rec_path)) if os.path.exists(rec_path) else []
  for h in holes:
    ck = os.path.join(h['dir'], 'ckpt_final.pt')
    have = os.path.exists(ck) and int(torch.load(ck, map_location='cpu').get('frames', 0)) >= h['budget'] - 1.5 * M
    if not have:
      have = (fetch(f'{BUCKET}/{h["tag"]}/runs/{h["vm"]}/{h["run"]}/ckpt_final.pt', ck) and
              int(torch.load(ck, map_location='cpu').get('frames', 0)) >= h['budget'] - 1.5 * M)
    if not have:
      print(f'  {h["tag"]}/{h["run"]}: no final network of {h["budget"] // M} M frames yet, skipped')
      continue
    for p in h['probes']:          # an empty file would otherwise stay if the test fails
      f = os.path.join(h['dir'], 'eval', f'{p}.json')
      if os.path.exists(f):
        os.remove(f)
    r = subprocess.run([args.python, '-m', 'code.evaluate', '--run', h['dir'], '--probes', ','.join(h['probes']),
                        '--episodes', '200', '--ckpt', 'final'], cwd=ROOT, capture_output=True, text=True)
    ok = r.returncode == 0 and all(state(os.path.join(h['dir'], 'eval', f'{p}.json'), h['budget']) == 'ok'
                                   for p in h['probes'])
    print(f'  {h["tag"]}/{h["run"]}: {"tests run again: " + ", ".join(h["probes"]) if ok else "FAILED " + r.stderr[-300:]}')
    if ok:
      rec = [x for x in rec if not (x['block'] == h['tag'] and x['run'] == h['run'])]
      rec.append(dict(block=h['tag'], run=h['run'], trained_M=h['budget'] // M, tests=h['probes']))
  os.makedirs(os.path.dirname(rec_path), exist_ok=True)
  json.dump(sorted(rec, key=lambda x: (x['block'], x['run'])), open(rec_path, 'w'), indent=1)
  print(f'{len(rec)} runs recorded in {rec_path}')


if __name__ == '__main__':
  main()
