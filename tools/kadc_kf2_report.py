"""Stage 2 of the keyframe study (CUB, 6 runs): gate against X1 and the first screen, then the candidates against kf2
and the old LOCO mix (loco_mix of X1). usage: python tools/kadc_kf2_report.py [X1 output root]"""
import glob
import json
import os
import sys

import numpy as np

X1 = sys.argv[1] if len(sys.argv) > 1 else '../sldc/my_run_out/kadc_x1'
EX = ('', '@71', '@72', '@73', '@74')
CAND = ('rec_l0.5', 'kf2_lev', 'rec2_lev', 'rec_l0.5_lev')
REF = ('rec2',)
SCREEN = 'k_cub200_224/seed1993'
load = lambda d: {t: json.load(open(os.path.join(d, f'task{t}.json')))['acc'] for t in range(10)}
last = lambda A, k: np.mean([A[9][k + e]['all'] for e in EX])
avg = lambda A, k: np.mean([A[0]['f_orig']['all']] + [A[t][k]['all'] for t in range(1, 10)])

runs = {}
print('## Gate\n')
for p in sorted(glob.glob('my_run_out/kadc_kf2/k*/seed[0-9][0-9][0-9][0-9]/preds.pt')):
    d = os.path.dirname(p)
    r = os.path.relpath(d, 'my_run_out/kadc_kf2')
    A, X = load(d), load(os.path.join(X1, r))
    g = max(abs(A[t]['kf2']['all'] - X[t]['loco_opt']['all']) for t in range(1, 10))
    g = max(g, max(abs(A[9]['kf2' + e]['all'] - X[9]['loco_opt' + e]['all']) for e in EX))
    g = max(g, max(abs(A[9][k]['all'] - X[9][k]['all']) for k in ('c_r2i_press', 'a_press', 'A', 'c_a2', 'F')))
    msg = f'- {r}: kf2 / chain / anchor / A / c_a2 / F vs X1: {g:.4f}'
    if r == SCREEN:
        S = load(os.path.join('my_run_out/kadc_kf', r))
        e = max(abs(A[t][k + x]['all'] - S[t][k + x]['all']) for k in ('kf2', 'rec2', 'rec_l0.5') for t in range(1, 10)
                for x in (EX if t == 9 else ('',)))
        el = max(abs(A[t]['kf2_lev']['all'] - S[t]['kf2_lev']['all']) for t in range(1, 10))
        msg += f'; vs the first screen: kf2 / rec2 / rec_l0.5 {e:.4f}, kf2_lev {el:.4f}'
    print(msg + ('' if g <= 0.01 else '  FAIL'))
    runs[r] = (A, X)

print('\n## Last (5 CA seeds) and Avg; differences with kf2 and with the old LOCO mix\n')
print('| run | loco_mix | kf2 | ' + ' | '.join(CAND + REF) + ' |')
print('|---' * (3 + len(CAND) + len(REF)) + '|')
D = {k: {'kf2': [], 'old': [], 'avg': [], 'avg_old': []} for k in CAND + REF}
for r, (A, X) in runs.items():
    base, old = last(A, 'kf2'), last(X, 'loco_mix')
    cells = []
    for k in CAND + REF:
        v = last(A, k)
        cells.append(f'{v:.2f} ({v - base:+.2f} / {v - old:+.2f})')
        if r != SCREEN:
            D[k]['kf2'].append(v - base)
            D[k]['old'].append(v - old)
            D[k]['avg'].append(avg(A, k) - avg(A, 'kf2'))
            D[k]['avg_old'].append(avg(A, k) - avg(X, 'loco_mix'))
    print(f'| {r}' + (' (screen)' if r == SCREEN else '') + f' | {old:.2f} | {base:.2f} | ' + ' | '.join(cells) + ' |')
print('\nCells: Last (vs kf2 / vs loco_mix).\n')
n = len(next(iter(D.values()))['kf2'])
print(f'## Criterion on the {n} runs other than the screen (mean dLast vs kf2 >= +0.3, > 0 in >= 4/5, mean dAvg >= -0.1)\n')
print('| variant | dLast vs kf2 | > 0 | dAvg vs kf2 | dLast vs loco_mix | > 0 | dAvg vs loco_mix | criterion |')
print('|---' * 8 + '|')
for k, v in D.items():
    if not v['kf2']:
        continue
    a = np.array(v['kf2'])
    ok = a.mean() >= 0.3 and (a > 0).sum() >= 4 and np.mean(v['avg']) >= -0.1 and n == 5
    print(f'| {k} | {a.mean():+.2f} | {(a > 0).sum()}/{n} | {np.mean(v["avg"]):+.2f} | {np.mean(v["old"]):+.2f} | '
          f'{(np.array(v["old"]) > 0).sum()}/{n} | {np.mean(v["avg_old"]):+.2f} | '
          + ('pass' if ok else ('incomplete' if n < 5 else 'fail')) + ' |')
