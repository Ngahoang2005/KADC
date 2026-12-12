"""R-ACF: gates 0-3 of the spec, Last / Avg of every variant, diagnostics T1-T3, weights by class age, timing, and a
paired bootstrap of R-ACF vs ACF on the test images (mean over the 5 CA seeds).
usage: python tools/kadc_racf_report.py [my_run_out/kadc_racf] [X1 output root]"""
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'my_run_out/kadc_racf'
X1 = sys.argv[2] if len(sys.argv) > 2 else '../sldc/my_run_out/kadc_x1'
EX = ('', '@71', '@72', '@73', '@74')
VARS = ['acf', 'racf_eq', 'racf', 'racf_ivw', 'acf_ivw', 'racf_orc', 'racf_l0.25', 'racf_l0.75',
        'c_r2i_press', 'a_press', 'A', 'c_a2']
NAME = {'acf': 'ACF', 'racf_eq': 'R-ACF-eq (λ=1)', 'racf': 'R-ACF (λ=0.5)', 'racf_ivw': 'R-ACF-ivw (λ=0)',
        'acf_ivw': 'ACF-ivw', 'racf_orc': 'R-ACF-oracle', 'racf_l0.25': 'R-ACF λ=0.25', 'racf_l0.75': 'R-ACF λ=0.75',
        'c_r2i_press': 'chuỗi', 'a_press': 'neo', 'A': 'SLDC tuyến tính', 'c_a2': 'SLDC phi tuyến yếu'}
load = lambda d: {t: json.load(open(os.path.join(d, f'task{t}.json'))) for t in range(10)}
last = lambda A, k: np.mean([A[9]['acc'][k + e]['all'] for e in EX])
AVG_KEY = {'A': 'f_a1', 'c_a2': 'f_a2'}  # SLDC: CA only at the last task here; its own per-task fcs give Avg
avg = lambda A, k: np.mean([A[0]['acc']['f_orig']['all']] + [A[t]['acc'][AVG_KEY.get(k, k)]['all'] for t in range(1, 10)])
nanmed = lambda x: float(np.nanmedian(x)) if np.isfinite(x).any() else float('nan')


def paired_boot(d, a='racf', b='acf', n=2000):
    P = torch.load(os.path.join(d, 'preds.pt'))
    y = P['y'].long()
    ca = torch.stack([(P['preds'][a + e].long() == y).float() for e in EX]).mean(0)
    cb = torch.stack([(P['preds'][b + e].long() == y).float() for e in EX]).mean(0)
    diff = (ca - cb).numpy()
    g = np.random.default_rng(0)
    bs = np.array([diff[g.integers(0, diff.size, diff.size)].mean() for _ in range(n)]) * 100
    return diff.mean() * 100, np.percentile(bs, [2.5, 97.5]), 2 * min((bs <= 0).mean(), (bs >= 0).mean())


runs = sorted(os.path.dirname(p) for p in glob.glob(ROOT + '/k*/seed[0-9][0-9][0-9][0-9]/preds.pt'))
R = {}
for d in runs:
    r = os.path.relpath(d, ROOT)
    A = load(d)
    R[r] = A
    keys = [k for k in VARS if k in A[9]['acc']]
    print(f'## {r}\n')
    x1 = os.path.join(X1, r)
    if os.path.isdir(x1):
        X = load(x1)
        g0 = last(A, 'acf') - last(X, 'mix_0.5')
        gt = max(abs(A[t]['acc']['acf']['all'] - X[t]['acc']['mix_0.5']['all']) for t in range(1, 10))
        print(f'Cổng 0: acf − X1 mix_0.5 = {g0:+.3f} Last (max |Δ| theo task {gt:.3f}) '
              + ('ĐẠT' if abs(g0) <= 0.05 else 'KHÔNG ĐẠT') + '\n')
    print('| biến thể | Last | Δ vs ACF | > ACF (CA seed) | Avg | lỗi µ T9 |\n|---|---|---|---|---|---|')
    for k in keys:
        pos = sum(A[9]['acc'][k + e]['all'] > A[9]['acc']['acf' + e]['all'] for e in EX)
        a = f'{avg(A, k):.2f}' if all(AVG_KEY.get(k, k) in A[t]['acc'] for t in range(1, 10)) else '–'
        print(f'| {NAME[k]} | {last(A, k):.2f} | {last(A, k) - last(A, "acf"):+.2f} | {pos}/5 | {a} | '
              f'{A[9].get("err", {}).get(k, float("nan")):.3f} |')
    print(f'| Oracle (µ*, Σ*), 1 CA seed | {A[9]["acc"]["F"]["all"]:.2f} | | | | |')
    m, ci, p = paired_boot(d)
    print(f'\nPaired bootstrap R-ACF − ACF (ảnh test, TB 5 CA seed): {m:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}], p = {p:.3f}')
    T1 = {k: nanmed([A[t]['racf_diag']['T1'][k] for t in range(2, 10)]) for k in A[9]['racf_diag']['T1']}
    T2 = {k: nanmed([A[t]['racf_diag']['T2'][k] for t in range(2, 10)]) for k in A[9]['racf_diag']['T2']}
    T3 = [A[t]['racf_diag']['T3']['same_sign'] for t in range(2, 10)]
    n3 = [A[t]['racf_diag']['T3']['n'] for t in range(2, 10)]
    print('\nT1 (trung vị t = 2..9): ' + ', '.join(f'{k} {v:.2f}' for k, v in T1.items()))
    print('T2 (trung vị): ' + ', '.join(f'{k} {v:.2f}' for k, v in T2.items()))
    print(f'T3 cùng dấu: trung vị theo task {nanmed(T3):.2f}, gộp {np.nansum(np.array(T3) * n3) / sum(n3):.2f} '
          f'({sum(n3)} lớp-task)')
    by_age = {}
    for t in range(2, 10):
        c = A[t]['racf_diag']['cls']
        for s, w, wi, ws in zip(c['s'], c['w'], c['w_ivw'], c['w_star']):
            if s < t - 1:
                by_age.setdefault(t - s, []).append((w, wi, ws))
    print('\nw (R-ACF) theo tuổi lớp: trung vị w / w_ivw / w*:')
    for age, v in sorted(by_age.items()):
        v = np.array(v)
        print(f'- tuổi {age}: {np.median(v[:, 0]):.2f} / {np.median(v[:, 1]):.2f} / {np.median(v[:, 2]):.2f} '
              f'(n = {len(v)}, w ∈ [{v[:, 0].min():.2f}, {v[:, 0].max():.2f}])')
    tm = {k: np.mean([A[t]['time_s'].get(k, 0) for t in range(1, 10)]) for k in A[9]['time_s']}
    print('\nThời gian TB mỗi task (s): ' + ', '.join(f'{k} {v:.1f}' for k, v in tm.items()) + '\n')

# gates 1-3 over datasets (stage A: seed 1993, alpha)
st = {r: R[r] for r in R if r.startswith('k_') and r.endswith('seed1993')}
if st:
    print('## Cổng giai đoạn A (seed 1993, α)\n')
    d1 = {r: last(A, 'racf_orc') - last(A, 'acf') for r, A in st.items()}
    d3 = {r: last(A, 'racf') - last(A, 'acf') for r, A in st.items()}
    t1 = {r: nanmed([A[t]['racf_diag']['T1']['spearman_Vsh_err'] for t in range(2, 10)]) for r, A in st.items()}
    t3 = {r: nanmed([A[t]['racf_diag']['T3']['same_sign'] for t in range(2, 10)]) for r, A in st.items()}
    for r in st:
        print(f'- {r}: oracle − ACF {d1[r]:+.2f}, R-ACF − ACF {d3[r]:+.2f}, T1 ρ {t1[r]:.2f}, T3 {t3[r]:.2f}')
    n = len(st)
    g1 = sum(v >= 1.0 for v in d1.values()) >= 2
    g2 = all(v >= 0.5 for v in t1.values()) and all(v >= 0.6 for v in t3.values())
    g3 = sum(v >= 0.5 for v in d3.values()) >= 2 and all(v >= -0.2 for v in d3.values())
    print(f'\nCổng 1 (trần ≥ 1.0 ở ≥ 2/{n}): {"ĐẠT" if g1 else "KHÔNG ĐẠT"}')
    print(f'Cổng 2 (T1 ≥ 0.5, T3 ≥ 0.6): {"ĐẠT" if g2 else "KHÔNG ĐẠT"}')
    print(f'Cổng 3 (R-ACF − ACF ≥ 0.5 ở ≥ 2/{n}, không tập nào < −0.2): {"ĐẠT" if g3 else "KHÔNG ĐẠT"}')
