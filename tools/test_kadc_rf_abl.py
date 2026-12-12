"""CPU tests of models/kadc_rf_abl.py: the shared configurations equal KADCRF exactly (gate 0), every variant
behaves as specified (recursion, k, propagation, Sigma, bootstrap, estimators)."""
import sys
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, __file__.rsplit('/tools/', 1)[0])
from models.kadc import Mom  # noqa: E402
from models.kadc_rf import KADCRF  # noqa: E402
from models.kadc_rf_abl import KADCRFAbl, VARIANTS  # noqa: E402

torch.manual_seed(0)
ok = lambda name, cond, extra='': print(f"{'PASS' if cond else 'FAIL'} {name} {extra}")
d, ncls, per, T = 12, 3, 60, 5
W, cv = [torch.eye(d)], [torch.zeros(d)]
for k in range(1, T):
    W.append(W[-1] @ (torch.eye(d) + 0.15 * torch.randn(d, d)))
    cv.append(cv[-1] + 0.3 * torch.randn(d))
Q = [0.8 * torch.randn(d, d) for _ in range(T)]
f = lambda z, k: z @ W[k] + cv[k] + (0.0 if k == 0 else 1.5) * torch.tanh(z @ Q[k])
zmean = {c: 2 * torch.randn(d) for c in range(ncls * T)}
zfix = {c: zmean[c] + torch.randn(400, d) for c in range(ncls * T)}
Zt = {t: torch.cat([zmean[c] + torch.randn(per, d) for c in range(ncls * t, ncls * (t + 1))]) for t in range(T)}


def make(cls):
    m = object.__new__(cls)
    m.device, m.seed, m.lam = 'cpu', 1993, 0.5
    m.rule = {'rf': 1.0, 'rf_prec': 0.5, 'rf_ivw': 0.0}
    m.st, m.intro, m.task_log, m.fcs, m.ops = {}, {}, {}, {}, {}
    m.orig = {}
    m.comp = NS(original_stats=m.orig, linear_stats={}, weak_nonlinear_stats={})
    m._ca = lambda fc, st, seed: dict(st)
    return m


M, A = make(KADCRF), make(KADCRFAbl)
for t in range(T):
    for m in (M, A):
        m._oracle_stats = lambda L, dm, t=t: {c: (f(zfix[c], t).mean(0), torch.eye(d)) for c in range(L._known_classes)}
        cls = list(range(ncls * t, ncls * (t + 1)))
        for c in cls:
            F = f(zfix[c], t)
            m.orig[c] = Mom(F.mean(0), torch.cov(F.T))
        Z = Zt[t]
        m.keys = list(range(t - 1)) if t > 0 else []
        buf = {'idx': [torch.arange(Z.size(0))], 'fb': [f(Z, max(t - 1, 0))], 'fa': [f(Z, t)],
               'y': [torch.cat([torch.full((per,), c) for c in cls])]}
        for k in m.keys:
            buf[k] = [f(Z, k)]
        m._buf = buf
        m._process(NS(_cur_task=t, _known_classes=ncls * t, _total_classes=ncls * (t + 1), _network=NS(fc=None)),
                   NS(nb_tasks=T))
    if t == 0:
        continue
    old = list(range(ncls * t))
    for v in ('rf', 'rf_prec', 'rf_ivw', 'acf', 'c_r2i_press', 'a_press'):
        dm = max((M.fcs[v][c].mean - A.fcs[v][c].mean).abs().max().item() for c in old)
        dc = max((M.fcs[v][c].cov - A.fcs[v][c].cov).abs().max().item() for c in old)
        ok(f't={t} gate 0 {v}', dm == 0 and dc == 0, f'{dm:.1e} {dc:.1e}')
    nd = [c for c in old if A.intro[c] != t - 1]
    if nd:
        dmean = lambda u, v: max((A.fcs[u][c].mean - A.fcs[v][c].mean).abs().max().item() for c in nd)
        dcov = lambda u, v: max((A.fcs[u][c].cov - A.fcs[v][c].cov).abs().max().item() for c in nd)
        ok(f't={t} covsh/covlg: mean = rf_ivw, Sigma differs',
           dmean('rf_ivw_covsh', 'rf_ivw') == 0 and dmean('rf_ivw_covlg', 'rf_ivw') == 0
           and dcov('rf_ivw_covsh', 'rf_ivw') > 0)
        ok(f't={t} nok / boot / noprop differ from rf_ivw',
           all(dmean(v, 'rf_ivw') > 0 for v in ('rf_ivw_nok', 'rf_ivw_boot')) and
           (t < 3 or dmean('rf_ivw_noprop', 'rf_ivw') > 0))
        ok(f't={t} rf_noint / rf_ridge0 / every fixed gamma / g_orc differ from rf',
           all(dmean(v, 'rf') > 0 for v in VARIANTS if v.startswith(('rf_noint', 'rf_ridge0', 'rf_g'))))
        eg = {v: A.task_log[t]['err'][v] for v in VARIANTS if v.startswith('rf_g') and v != 'rf_g_orc'}
        print('   fixed-gamma err', {k: round(x, 2) for k, x in eg.items()}, 'g_orc', round(A.task_log[t]['err']['rf_g_orc'], 2),
              'press', round(A.task_log[t]['err']['rf'], 2), 'gamma g_orc', A.task_log[t]['gamma']['g_orc'])
        print('   err', {k: round(x, 3) for k, x in A.task_log[t]['err'].items()})
        print('   g  ', {k: round(x, 3) for k, x in A.task_log[t]['g_by_variant'].items()})
ok('CA configs', sorted(A.fcs) == sorted([v + e for v in list(VARIANTS) + ['c_r2i_press', 'a_press', 'A', 'c_a2']
                                          for e in ('', '@71', '@72', '@73', '@74')] + ['F']))
