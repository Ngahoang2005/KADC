"""ACF ablations: gate against the ACF run and X1, then Last / Avg of every variant per seed and mean +- std.
usage: python tools/kadc_acf_abl_report.py [X1 output root] [my_run_out/kadc_acf] [my_run_out/kadc_acf_abl]"""
import glob
import json
import os
import sys

import numpy as np

X1 = sys.argv[1] if len(sys.argv) > 1 else '../sldc/my_run_out/kadc_x1'
ACF = sys.argv[2] if len(sys.argv) > 2 else 'my_run_out/kadc_acf'
ROOT = sys.argv[3] if len(sys.argv) > 3 else 'my_run_out/kadc_acf_abl'
EX = ('', '@71', '@72', '@73', '@74')
load = lambda d: {t: json.load(open(os.path.join(d, f'task{t}.json'))) for t in range(10)}
last = lambda A, k: np.mean([A[9]['acc'][k + e]['all'] for e in EX])
avg = lambda A, k: np.mean([A[0]['acc']['f_orig']['all']] + [A[t]['acc'][k]['all'] for t in range(1, 10)])
ROWS = [('acf', 'ACF (w = 0.5, PRESS)'),
        ('acf_noint', 'bỏ intercept'), ('acf_ridge0', 'ridge về 0 thay vì về I'),
        ('c_r2i_press', 'chỉ chuỗi'), ('a_press', 'chỉ neo'),
        ('acf_cov_ch', 'Σ chỉ từ chuỗi'), ('acf_cov_an', 'Σ chỉ từ neo'), ('acf_mixcov', 'Σ + ddᵀ/4'),
        ('acf_g0.0001', 'γ = 1e-4 cố định'), ('acf_g0.01', 'γ = 1e-2 cố định'), ('acf_g1', 'γ = 1 cố định'),
        ('acf_g_orc', 'γ oracle'),
        ('acf_w0.25', 'w = 0.25'), ('acf_w0.75', 'w = 0.75'), ('acf_press', 'w theo PRESS'), ('acf_wstar', 'w* oracle'),
        ('A', 'SLDC tuyến tính'), ('c_a2', 'SLDC phi tuyến yếu')]

R = {}
for p in sorted(glob.glob(ROOT + '/k*/seed[0-9][0-9][0-9][0-9]/preds.pt')):
    d = os.path.dirname(p)
    r = os.path.relpath(d, ROOT)
    A = load(d)
    gates = []
    if os.path.isdir(os.path.join(ACF, r)):
        B = load(os.path.join(ACF, r))
        gates.append(max(abs(A[t]['acc'][k]['all'] - B[t]['acc'][k]['all'])
                         for k in ('acf', 'acf_mixcov', 'acf_press', 'c_r2i_press', 'a_press') for t in range(1, 10)))
    if os.path.isdir(os.path.join(X1, r)):
        X = load(os.path.join(X1, r))
        gates.append(max(abs(A[t]['acc'][a]['all'] - X[t]['acc'][b]['all']) for a, b in
                         (('acf', 'mix_0.5'), ('acf_w0.25', 'mix_0.25'), ('acf_w0.75', 'mix_0.75')) for t in range(1, 10)))
        gates.append(max(abs(A[9]['acc'][k + e]['all'] - X[9]['acc'][k + e]['all'])
                         for k in ('c_r2i_press', 'a_press', 'A', 'c_a2') for e in EX))
    g = max(gates) if gates else float('nan')
    print(f'- {r}: gate vs ACF / X1 {g:.4f}' + ('' if g <= 0.01 else '  FAIL'))
    R.setdefault(r.split('/')[0], {})[r.split('/')[1]] = A

for ds, S in R.items():
    seeds = sorted(S)
    print(f'\n## {ds} ({len(seeds)} seeds)\n')
    print('| biến thể | ' + ' | '.join(s[4:] for s in seeds) + ' | Last mean ± std | Δ vs ACF | Avg mean ± std | '
          'lỗi µ vs oracle (T9) |')
    print('|---' * (len(seeds) + 5) + '|')
    base = np.mean([last(S[s], 'acf') for s in seeds])
    for k, name in ROWS:
        L = [last(S[s], k) for s in seeds]
        a = [avg(S[s], k) for s in seeds] if all(k in S[s][t]['acc'] for s in seeds for t in range(1, 10)) else None
        e = [S[s][9]['err'][k] for s in seeds if k in S[s][9].get('err', {})]
        print(f'| {name} | ' + ' | '.join(f'{x:.2f}' for x in L) + f' | {np.mean(L):.2f} ± {np.std(L):.2f} | '
              f'{np.mean(L) - base:+.2f} | ' + (f'{np.mean(a):.2f} ± {np.std(a):.2f}' if a else '–') + ' | '
              + (f'{np.mean(e):.3f}' if e else '–') + ' |')
    print('\nγ (trung vị qua task và nguồn): ' + ', '.join(
        f'{k} {np.median([v for s in seeds for t in range(1, 10) for kk, v in S[s][t]["gamma"][k].items()]):.3g}'
        for k in ('press', 'noint', 'ridge0', 'g_orc')))
    ws = [v for s in seeds for t in range(2, 10) for kk, v in S[s][t]['w_star'].items() if int(kk) < t - 1]
    print(f'w* oracle (nguồn cũ hơn t-1): trung vị {np.median(ws):.2f}, [{min(ws):.2f}, {max(ws):.2f}]')
