"""ARC screen: gate against X1, then arc and its diagnostics against kf2 and the old LOCO mix (loco_mix of X1).
usage: python tools/kadc_arc_report.py [X1 output root] [my_run_out/kadc_arc | my_run_out/kadc_arcg]"""
import glob
import json
import os
import sys

import numpy as np

X1 = sys.argv[1] if len(sys.argv) > 1 else '../sldc/my_run_out/kadc_x1'
EX = ('', '@71', '@72', '@73', '@74')
ROOT = sys.argv[2] if len(sys.argv) > 2 else 'my_run_out/kadc_arc'
CAND = ('arcg', 'avg3', 'avg2', 'res') if 'arcg' in ROOT else ('arc', 'res', 'arc_eq', 'arc_san')
load = lambda d: {t: json.load(open(os.path.join(d, f'task{t}.json'))) for t in range(10)}
last = lambda A, k: np.mean([A[9]['acc'][k + e]['all'] for e in EX])
avg = lambda A, k: np.mean([A[0]['acc']['f_orig']['all']] + [A[t]['acc'][k]['all'] for t in range(1, 10)])

for p in sorted(glob.glob(ROOT + '/k*/seed[0-9][0-9][0-9][0-9]/preds.pt')):
    d = os.path.dirname(p)
    r = os.path.relpath(d, ROOT)
    A, X = load(d), load(os.path.join(X1, r))
    g = max(abs(A[t]['acc']['kf2']['all'] - X[t]['acc']['loco_opt']['all']) for t in range(1, 10))
    g = max(g, max(abs(A[9]['acc']['kf2' + e]['all'] - X[9]['acc']['loco_opt' + e]['all']) for e in EX))
    g = max(g, max(abs(A[9]['acc'][k]['all'] - X[9]['acc'][k]['all'])
                   for k in ('c_r2i_press', 'a_press', 'A', 'c_a2', 'F')))
    print(f'## {r}\n\nGate kf2 / chain / anchor / A / c_a2 / F vs X1: {g:.4f}' + ('' if g <= 0.01 else '  FAIL')
          + f'; token check {A[1].get("tok_check", float("nan")):.2e}\n')
    base, old = last(A, 'kf2'), last(X, 'loco_mix')
    print('| variant | Last | vs kf2 | > 0 (CA seeds) | vs loco_mix | Avg | dAvg vs kf2 |')
    print('|---' * 7 + '|')
    print(f'| loco_mix (X1) | {old:.2f} | | | | {avg(X, "loco_mix"):.2f} | |')
    print(f'| kf2 | {base:.2f} | | | | {avg(A, "kf2"):.2f} | |')
    for k in CAND:
        pos = sum(A[9]['acc'][k + e]['all'] > A[9]['acc']['kf2' + e]['all'] for e in EX)
        print(f'| {k} | {last(A, k):.2f} | {last(A, k) - base:+.2f} | {pos}/5 | {last(A, k) - old:+.2f} | '
              f'{avg(A, k):.2f} | {avg(A, k) - avg(A, "kf2"):+.2f} |')
    if 'arc_orc' in A[9]['acc']:
        print(f'| arc_orc (CA seed 0) | {A[9]["acc"]["arc_orc"]["all"]:.2f} | | | | | |')
    if 'arcg' in ROOT:
        for t in range(1, 10):
            r = [v['r'] for v in A[t]['res'].values()]
            print(f'- task {t}: gate open {A[t]["gate_open"]:.2f}, r median {np.median(r):.3f} [{min(r):.3f}, {max(r):.3f}]')
        print('\n' + json.dumps(A[9].get('oracle', {})))
        continue
    print('\n| task | w per source (anchor, [chain], res) | Sigma | res fit / move / drift (mean over s) |')
    print('|---|---|---|---|')
    for t in range(1, 10):
        L = A[t]
        w = '; '.join('/'.join(f'{x:.2f}' for x in v) for v in L['w_arc'].values())
        sg = ' '.join(L['sig'].values())
        rs = [np.mean([v[k] for v in L['res'].values()]) for k in ('fit', 'move', 'drift')]
        print(f'| {t} | {w} | {sg} | {rs[0]:.3f} / {rs[1]:.3f} / {rs[2]:.2f} |')
    o = A[9].get('oracle', {})
    if o:
        print('\ntr Sigma / tr Sigma* at the last task (mean over sources): '
              + ', '.join(f'{k} {np.mean([v["tr_ratio"][k] for v in o.values()]):.2f}' for k in ('an', 'res', 'mid')))
