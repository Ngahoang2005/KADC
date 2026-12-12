"""KF tables for one run: Last over the CA seeds, Avg, paired differences with kf2, weights, LOCO vs true path errors,
leverage vs error. usage: python tools/kadc_kf_report.py my_run_out/kadc_kf/k_cub200_224/seed1993"""
import json
import sys

import numpy as np
import torch
from scipy.stats import binomtest, spearmanr

d = sys.argv[1]
T = {t: json.load(open(f'{d}/task{t}.json')) for t in range(10)}
P = torch.load(f'{d}/preds.pt')
acc = T[9]['acc']
EX = ('', '@71', '@72', '@73', '@74')
names = [k for k in acc if '@' not in k and k + '@71' in acc]
last = {k: np.array([acc[k + e]['all'] for e in EX]) for k in names}
avg = {k: np.mean([T[0]['acc']['f_orig']['all']] + [T[t]['acc'][k]['all'] for t in range(1, 10)])
       for k in names if all(k in T[t]['acc'] for t in range(1, 10))}
base = max(('A', 'c_a2'), key=lambda k: last[k].mean())
y = P['y']
rng = np.random.default_rng(0)

print(f'# KF report: {d}\n')
print(f'Best SLDC: {base} ({last[base].mean():.2f}). Chain {acc["c_r2i_press"]["all"]:.2f}, anchor {acc["a_press"]["all"]:.2f}, '
      f'F {acc["F"]["all"]:.2f} (CA seed 0).\n')
print('| variant | Last (5 CA seeds) | sd | Last seed 0 | Avg | dLast vs kf2 (per CA seed) | >0 | McNemar p (seed 0) | 95% CI (seed 0) |')
print('|---' * 9 + '|')
for k in names:
    dl = last[k] - last['kf2']
    a, b = P['preds'][k] == y, P['preds']['kf2'] == y
    n10, n01, n = int((a & ~b).sum()), int((~a & b).sum()), y.numel()
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    dr = rng.multinomial(n, [n10 / n, n01 / n, 1 - (n10 + n01) / n], size=10000)
    lo, hi = np.percentile(100.0 * (dr[:, 0] - dr[:, 1]) / n, [2.5, 97.5])
    print(f'| {k} | {last[k].mean():.2f} | {last[k].std():.2f} | {last[k][0]:.2f} | '
          + (f'{avg[k]:.2f}' if k in avg else '-') + f' | {dl.mean():+.2f} (' + ' '.join(f'{v:+.2f}' for v in dl)
          + f') | {(dl > 0).sum()}/5 | {p:.3g} | [{lo:+.2f}, {hi:+.2f}] |')

print('\n## Weights at the last task (per source task s; path order: anchor k = s ... chain k = t-1)\n')
W = T[9]['w']
for v in ('kf2', 'kf_l0', 'kf_l0.5', 'kf_l1', 'kf_l0_aff', 'rec2', 'rec_l0.5'):
    print(f'- {v}: ' + '; '.join(f's={s}: ' + ' '.join(f'{x:.2f}' for x in w) for s, w in W[v].items()))
for v in ('kf2_orc', 'kf_orc'):
    print(f'- {v}: ' + '; '.join(f's={s}: ' + ' '.join(f'{x:.2f}' for x in w) for s, w in T[9]['w_orc'][v].items()))

print('\n## LOCO estimate vs true error of each path (last task, mean squared error of a class mean)\n')
print('| s | paths k | LOCO MSE | true MSE | Spearman | argmin LOCO / true |')
print('|---' * 6 + '|')
rhos = []
for s, o in T[9]['oracle'].items():
    lo_, tr_ = np.diag(o['C_loco']), np.diag(o['C_true'])
    rho = spearmanr(lo_, tr_).correlation if len(lo_) >= 3 else float('nan')
    if len(lo_) >= 3:
        rhos.append(rho)
    print(f'| {s} | {o["keys"]} | ' + ' '.join(f'{v:.3g}' for v in lo_) + ' | ' + ' '.join(f'{v:.3g}' for v in tr_)
          + f' | {rho:.2f} | {o["keys"][int(np.argmin(lo_))]} / {o["keys"][int(np.argmin(tr_))]} |')
print(f'\nMean Spearman over sources with >= 3 paths: {np.nanmean(rhos):.2f}')
lev = [r for o in T[9]['oracle'].values() for r in o.get('lev_err_rho', [])]
if lev:
    print(f'Leverage vs true class error (Spearman per (s, k)): mean {np.nanmean(lev):.2f}, '
          f'positive {np.sum(np.array(lev) > 0)}/{len(lev)}')
print('\nTime per task (s): ' + ', '.join(f't{t}: ' + str({k: round(v) for k, v in T[t].get('time_s', {}).items()})
                                          for t in (1, 5, 9)))
