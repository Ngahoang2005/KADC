"""ACF: gate against X1 (acf = mix_0.5), Last / Avg against the LOCO mixes of X1, error decomposition, PRESS vs age.
usage: python tools/kadc_acf_report.py [X1 output root] [my_run_out/kadc_acf]"""
import glob
import json
import os
import sys

import numpy as np

X1 = sys.argv[1] if len(sys.argv) > 1 else '../sldc/my_run_out/kadc_x1'
ROOT = sys.argv[2] if len(sys.argv) > 2 else 'my_run_out/kadc_acf'
EX = ('', '@71', '@72', '@73', '@74')
load = lambda d: {t: json.load(open(os.path.join(d, f'task{t}.json'))) for t in range(10)}
last = lambda A, k: np.mean([A[9]['acc'][k + e]['all'] for e in EX])
avg = lambda A, k: np.mean([A[0]['acc']['f_orig']['all']] + [A[t]['acc'][k]['all'] for t in range(1, 10)])

SUM = {}
for p in sorted(glob.glob(ROOT + '/k*/seed[0-9][0-9][0-9][0-9]/preds.pt')):
    d = os.path.dirname(p)
    r = os.path.relpath(d, ROOT)
    A = load(d)
    if not os.path.isdir(os.path.join(X1, r)):  # no X1 (CIFAR): ACF variants only
        print(f'## {r} (no X1)\n\n| variant | Last | Avg |\n|---|---|---|')
        for k in ('acf', 'acf_mixcov', 'acf_press', 'c_r2i_press', 'a_press', 'c_a2'):
            print(f'| {k} | {last(A, k):.2f} | {avg(A, k) if k != "c_a2" else float("nan"):.2f} |')
        SUM.setdefault(r.split('/')[0], []).append({k: last(A, k) for k in ('acf', 'c_r2i_press', 'a_press')})
        continue
    X = load(os.path.join(X1, r))
    g = max(abs(A[t]['acc']['acf']['all'] - X[t]['acc']['mix_0.5']['all']) for t in range(1, 10))
    g = max(g, max(abs(A[9]['acc']['acf' + e]['all'] - X[9]['acc']['mix_0.5' + e]['all']) for e in EX))
    g = max(g, max(abs(A[9]['acc'][k + e]['all'] - X[9]['acc'][k + e]['all'])
                   for k in ('c_r2i_press', 'a_press', 'A', 'c_a2') for e in EX))
    print(f'## {r}\n\nGate acf = mix_0.5, chain, anchor, A, c_a2 vs X1: {g:.4f}' + ('' if g <= 0.01 else '  FAIL') + '\n')
    base = last(X, 'loco_opt')
    print('| variant | Last | vs loco_opt | > loco_opt (CA seeds) | Avg |')
    print('|---' * 5 + '|')
    for k, S in [('loco_opt', X), ('loco_mix', X), ('w_orc', X), ('acf', A), ('acf_mixcov', A), ('acf_press', A),
                 ('c_r2i_press', A), ('a_press', A), ('c_a2', A)]:
        pos = sum(S[9]['acc'][k + e]['all'] > X[9]['acc']['loco_opt' + e]['all'] for e in EX)
        a = f'{avg(S, k):.2f}' if all(k in S[t]['acc'] for t in range(1, 10)) else ''
        print(f'| {k}{" (X1)" if S is X else ""} | {last(S, k):.2f} | {last(S, k) - base:+.2f} | {pos}/5 | {a} |')
    SUM.setdefault(r.split('/')[0], []).append({**{k: last(X, k) for k in ('loco_opt', 'loco_mix', 'w_orc')},
                                                **{k: last(A, k) for k in ('acf', 'acf_mixcov', 'acf_press',
                                                                           'c_r2i_press', 'a_press')}})
    print('\n| source s | age | MSE ch | MSE an | rho | D | w* | w_press | MSE(0.5) | MSE(w_press) | MSE(w*) |')
    print('|---' * 11 + '|')
    for s, v in A[9]['decomp'].items():
        print(f'| {s} | {v["age"]} | {v["mse_ch"]:.3f} | {v["mse_an"]:.3f} | {v["rho"]:.2f} | {v["D"]:.3f} | '
              f'{v["w_star"]:.2f} | {A[9]["w_press"][s]:.2f} | {v["mse_0.5"]:.3f} | {v["mse_press"]:.3f} | '
              f'{v["mse_wstar"]:.3f} |')
    print('\nPer-sample PRESS of the edge s -> t by age t - s (mean over t):')
    by_age = {}
    for t in range(1, 10):
        for s, v in A[t]['press']['edge'].items():
            by_age.setdefault(t - int(s), []).append(v)
    print(', '.join(f'{a}: {np.mean(v):.4f}' for a, v in sorted(by_age.items())))

print('\n## Mean Last over seeds\n')
for ds, L in SUM.items():
    ks = list(L[0])
    print(f'- {ds} ({len(L)} seeds): ' + ', '.join(f'{k} {np.mean([x[k] for x in L]):.2f}' for k in ks))
