"""KF replay gate against the X1 replay of the same run: kf2 = loco_opt at every task and at every CA seed of the last
task; the chain, the anchor, A, c_a2 and F = X1 at the last task; the LOCO num / den = X1; kf_l0 = kf2 while only two
paths exist (tasks 1-2). usage: python tools/kadc_kf_gate.py [X1 output root]"""
import glob
import json
import os
import sys

X1 = sys.argv[1] if len(sys.argv) > 1 else '../sldc/my_run_out/kadc_x1'
ok_all = True
for p in sorted(glob.glob('my_run_out/kadc_kf/k*/seed[0-9][0-9][0-9][0-9]/preds.pt')):
    d = os.path.dirname(p)
    r = os.path.relpath(d, 'my_run_out/kadc_kf')
    a = {t: json.load(open(os.path.join(d, f'task{t}.json'))) for t in range(10)}
    x = {t: json.load(open(os.path.join(X1, r, f'task{t}.json'))) for t in range(10)}
    kf2 = max(abs(a[t]['acc']['kf2']['all'] - x[t]['acc']['loco_opt']['all']) for t in range(1, 10))
    seeds = max(abs(a[9]['acc'][f'kf2{e}']['all'] - x[9]['acc'][f'loco_opt{e}']['all']) for e in ('@71', '@72', '@73', '@74'))
    last = max(abs(a[9]['acc'][k]['all'] - x[9]['acc'][k]['all']) for k in ('c_r2i_press', 'a_press', 'A', 'c_a2', 'F'))
    loco = max(abs(a[t]['loco'][m][s] - x[t]['loco'][m][s]) / max(abs(x[t]['loco'][m][s]), 1e-12)
               for t in range(2, 10) for m in ('num', 'den') for s in a[t]['loco'][m])
    two = max(abs(a[t]['acc']['kf_l0']['all'] - a[t]['acc']['kf2']['all']) for t in (1, 2))
    ok = max(kf2, seeds, last, two) <= 0.01 and loco <= 1e-9
    ok_all &= ok
    print(f'{r}: kf2 vs loco_opt (all tasks) {kf2:.4f}  (CA seeds) {seeds:.4f}  chain/anchor/A/c_a2/F {last:.4f}  '
          f'LOCO num/den (rel) {loco:.1e}  kf_l0 vs kf2 (tasks 1-2) {two:.4f}' + ('' if ok else '  FAIL'))
print('PASS' if ok_all else 'FAIL')
