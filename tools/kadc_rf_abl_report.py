"""RF ablations: Last (mean of 5 CA seeds) / Avg per variant, mean +- std over seeds, Last minus the group reference
per seed, and gate 0 (shared configurations equal the KADCRF runs).
usage: python tools/kadc_rf_abl_report.py [my_run_out/kadc_rf_abl] [my_run_out/kadc_rf]"""
import glob
import json
import os
import sys

import numpy as np

GAMMAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)  # = models.kadc.E1_GAMMAS

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'my_run_out/kadc_rf_abl'
MAIN = sys.argv[2] if len(sys.argv) > 2 else 'my_run_out/kadc_rf'
EX = ('', '@71', '@72', '@73', '@74')
AVG_KEY = {'A': 'f_a1', 'c_a2': 'f_a2'}
GROUPS = [('Gain (đệ quy, dạng đóng)', 'rf', ['rf', 'rf_l0.75', 'rf_prec', 'rf_l0.25', 'rf_ivw', 'rf_orc']),
          ('Đệ quy hay không', None, ['acf', 'rf', 'acf_prec', 'rf_prec', 'acf_ivw', 'rf_ivw']),
          ('Tín hiệu phương sai', 'rf_ivw', ['rf_ivw', 'rf_ivw_nok', 'rf_ivw_noprop', 'rf_ivw_boot']),
          ('Σ', 'rf_ivw', ['rf_ivw', 'rf_ivw_covsh', 'rf_ivw_covlg']),
          ('Estimator (g = 1/2)', 'rf', ['rf', 'rf_noint', 'rf_ridge0']),
          ('Chọn γ (g = 1/2): PRESS vs γ cố định (quét lưới) vs γ oracle', 'rf', ['rf'] + [f'rf_g{g:g}' for g in GAMMAS] + ['rf_g_orc']),
          ('Tham chiếu', None, ['c_r2i_press', 'a_press', 'A', 'c_a2'])]
PAIR = {'rf': 'acf', 'rf_prec': 'acf_prec', 'rf_ivw': 'acf_ivw'}
load = lambda d: {t: json.load(open(os.path.join(d, f'task{t}.json'))) for t in range(10)}
last = lambda A, k: np.mean([A[9]['acc'][k + e]['all'] for e in EX])
avg = lambda A, k: np.mean([A[0]['acc']['f_orig']['all']] + [A[t]['acc'][AVG_KEY.get(k, k)]['all'] for t in range(1, 10)])

runs = {}
for p in sorted(glob.glob(ROOT + '/k*_*/seed*/preds.pt')):
    d = os.path.dirname(p)
    ds, sd = d.split('/')[-2:]
    runs.setdefault(ds, {})[sd] = load(d)
for ds, S in runs.items():
    print(f'## {ds} ({len(S)} seed: {", ".join(S)})\n')
    for sd, A in S.items():
        m = os.path.join(MAIN, ds, sd)
        if os.path.isfile(os.path.join(m, 'task9.json')):
            M = load(m)
            g0 = max(abs(last(A, k) - last(M, k)) for k in ('rf', 'rf_prec', 'rf_ivw', 'acf'))
            print(f'Cổng 0 {sd}: max |Δ Last| với run chính = {g0:.3f} ' + ('ĐẠT' if g0 <= 0.05 else 'KHÔNG ĐẠT'))
    print(f'\nOracle: {np.mean([A[9]["acc"]["F"]["all"] for A in S.values()]):.2f}\n')
    for name, ref, ks in GROUPS:
        print(f'### {name}\n\n| biến thể | Last | Avg | Δ Last theo seed |\n|---|---|---|---|')
        for k in ks:
            L = [last(A, k) for A in S.values()]
            V = [avg(A, k) for A in S.values()]
            r = ref if ref else PAIR.get(k)
            dl = ' / '.join(f'{last(A, k) - last(A, r):+.2f}' for A in S.values()) + f' (vs {r})' if r and r != k else ''
            sdv = f' ± {np.std(L, ddof=1):.2f}' if len(L) > 1 else ''
            print(f'| {k} | {np.mean(L):.2f}{sdv} | {np.mean(V):.2f} | {dl} |')
        print()
    fx = {f'rf_g{g:g}': np.mean([last(A, f'rf_g{g:g}') for A in S.values()]) for g in GAMMAS}
    b = max(fx, key=fx.get)
    print(f'γ cố định tốt nhất (chọn trên test, cận trên của mọi γ chung): {b} = {fx[b]:.2f}; PRESS (rf) − tốt nhất: '
          + ' / '.join(f'{last(A, "rf") - last(A, b):+.2f}' for A in S.values()) + ' theo seed\n')
    err = {k: np.mean([A[9]['err'][k] for A in S.values()]) for k in next(iter(S.values()))[9]['err']}
    print('Sai số µ ở task cuối: ' + ', '.join(f'{k} {v:.2f}' for k, v in err.items()) + '\n')
