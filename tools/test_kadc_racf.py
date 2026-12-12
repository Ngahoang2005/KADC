"""CPU tests of models/kadc_racf.py on a synthetic drifting feature space (no GPU, no data)."""
import math
import sys
from types import SimpleNamespace as NS

import numpy as np
import scipy.stats
import torch

sys.path.insert(0, '/home/tahuuloc/Documents/httn/KADC')
from models.kadc import Mom, PRESS_GRID  # noqa: E402
from models.kadc_racf import KADCRACF, _tcov, _spearman  # noqa: E402

torch.manual_seed(0)
torch.set_default_dtype(torch.float32)
ok = lambda name, cond, extra='': print(f"{'PASS' if cond else 'FAIL'} {name} {extra}")

# ---- helpers ----
A = torch.randn(7, 40, 5).double()
B = torch.randn(7, 40, 5).double()
ref = np.array([sum(np.cov(A[:, c, j].numpy(), B[:, c, j].numpy())[0, 1] for j in range(5)) for c in range(40)])
ok('_tcov vs numpy', np.allclose(_tcov(A, B).numpy(), ref))
x, y = torch.randn(50), torch.randn(50)
ok('_spearman vs scipy', abs(_spearman(x, y) - scipy.stats.spearmanr(x, y)[0]) < 1e-6)

# ---- synthetic world: f_k(z) = z W_k + c_k, classes of task s have latent means drawn once ----
d, ncls, per, T = 12, 3, 60, 4
W = [torch.eye(d)]
cvec = [torch.zeros(d)]
for k in range(1, T):
    W.append(W[-1] @ (torch.eye(d) + 0.15 * torch.randn(d, d)))
    cvec.append(cvec[-1] + 0.3 * torch.randn(d))
Q = [0.8 * torch.randn(d, d) for _ in range(T)]
f = lambda z, k: z @ W[k] + cvec[k] + (0.0 if k == 0 else 1.5) * torch.tanh(z @ Q[k])  # nonlinear drift
zmean = {c: 2 * torch.randn(d) for c in range(ncls * T)}
draw = lambda c, m: zmean[c] + torch.randn(m, d)
zfix = {c: draw(c, 400) for c in range(ncls * T)}  # "training images" of each class

orig = {}
m = object.__new__(KADCRACF)
m.device, m.seed, m.lam, m.nboot = 'cpu', 1993, 0.5, 20
m.rule = {'racf_eq': 1.0, 'racf': 0.5, 'racf_ivw': 0.0, 'racf_orc': 'orc'}
m.st, m.intro, m.task_log, m.fcs, m.ops = {}, {}, {}, {}, {}
comp = NS(original_stats=orig, linear_stats={}, weak_nonlinear_stats={})
m.comp = comp
cur = {}
m._oracle_stats = lambda learner, dm: {c: (f(zfix[c], cur['t']).mean(0), torch.eye(d)) for c in range(learner._known_classes)}
calls = []
def _ca(fc, st, seed):
    calls.append(st)
    return ('ca', seed)
m._ca = _ca

chain_ref = {}
for t in range(T):
    cur['t'] = t
    cls = list(range(ncls * t, ncls * (t + 1)))
    for c in cls:
        F = f(zfix[c], t)
        orig[c] = Mom(F.mean(0), torch.cov(F.T))
    Z = torch.cat([draw(c, per) for c in cls])
    Y = torch.cat([torch.full((per,), c) for c in cls])
    m.keys = list(range(t - 1)) if t > 0 else []
    buf = {'idx': [torch.arange(Z.size(0))], 'fb': [f(Z, max(t - 1, 0))], 'fa': [f(Z, t)], 'y': [Y]}
    for k in m.keys:
        buf[k] = [f(Z, k)]
    m._buf = buf
    learner = NS(_cur_task=t, _known_classes=ncls * t, _total_classes=ncls * (t + 1), _network=NS(fc=None))
    calls.clear()
    m._process(learner, NS(nb_tasks=T))
    nse = 5 if t == T - 1 else 1
    order = ['acf', 'acf_ivw', 'racf_eq', 'racf', 'racf_ivw', 'racf_orc', 'c_r2i_press', 'a_press']
    m._fused_dbg = {k: calls[i * nse] for i, k in enumerate(order)} if t > 0 else {}
    m._res_dbg = getattr(m, 'last_res', None)
    if t == 0:
        chain_ref = {c: orig[c] for c in cls}
        continue
    # reference ACF by hand
    Xs = {k: f(Z, k) for k in range(t)}
    Fn = f(Z, t)
    opsr = {}
    for s in range(t):
        of, pr = m.r2i_fit(Xs[s], Fn)
        opsr[s] = of(m._argmin(pr, PRESS_GRID)[0])
    old = list(range(ncls * t))
    chain_ref = {c: m.r2i_apply(opsr[t - 1], chain_ref[c]) for c in old}
    anch = {c: m.r2i_apply(opsr[m.intro[c]], orig[c]) for c in old}
    acf_ref = {c: 0.5 * anch[c].mean + 0.5 * chain_ref[c].mean for c in old}
    acf_cov = {c: 0.5 * anch[c].cov + 0.5 * chain_ref[c].cov for c in old}
    log = m.task_log[t]
    D = log['racf_diag']['cls']
    w = torch.tensor(D['w'])
    s_ = torch.tensor(D['s'])
    print(f'--- t={t}: a={log["racf_diag"]["a"]:.3f}, T1={log["racf_diag"]["T1"]}, T3={log["racf_diag"]["T3"]}')
    ok(f't={t} w in [0,1]', bool(((w >= 0) & (w <= 1)).all()))
    ok(f't={t} w = 0 for s = t-1', bool((w[s_ == t - 1] == 0).all()))
    ok(f't={t} V >= 0 (all variants)', all(v[1] >= -1e-9 for st in m.st.values() for v in st.values()))
    for c in chain_ref:
        chain_ref[c] = Mom(chain_ref[c].mean, chain_ref[c].cov)
    ok(f't={t} pure chain state = hand chain',
       max((m.st['chain'][c][0].mean - chain_ref[c].mean).abs().max().item() for c in old) < 1e-4)
    for c in range(ncls * t, ncls * (t + 1)):
        chain_ref[c] = orig[c]
    m_acf = m._fused_dbg['acf']
    ok(f't={t} acf = hand ACF (mean, cov)',
       max((m_acf[c].mean - acf_ref[c]).abs().max().item() for c in old) < 1e-4 and
       max((m_acf[c].cov - acf_cov[c]).abs().max().item() for c in old) < 1e-4)
    eqd = max((m._fused_dbg['racf_eq'][c].mean - m_acf[c].mean).abs().max().item() for c in old)
    if t <= 2:
        ok(f't={t} racf_eq = acf (no recursion effect yet)', eqd < 1e-4, f'{eqd:.2e}')
    else:
        ok(f't={t} racf_eq != acf (recursion acts)', eqd > 1e-4, f'{eqd:.2e}')
    R = m._res_dbg
    ws = R['racf_orc']['w'][s_ != t - 1]
    wstar = R['racf_orc']['w_star'][s_ != t - 1]
    ok(f't={t} racf_orc uses w*', torch.allclose(ws, wstar))
    ok(f't={t} racf_eq w = 0.5 (s < t-1)', bool((R['racf_eq']['w'][s_ != t - 1] == 0.5).all()))
    lam_ok = torch.allclose(R['racf']['w'][s_ != t - 1], 0.25 + 0.5 * R['racf']['w_ivw'][s_ != t - 1])
    ok(f't={t} racf w = 0.5*0.5 + 0.5*w_ivw', lam_ok)
    ok(f't={t} CA configs', sorted(k for k in m.fcs) == sorted(
        ['acf', 'acf_ivw', 'racf_eq', 'racf', 'racf_ivw', 'racf_orc', 'c_r2i_press', 'a_press']
        + ([f'{k}@{e}' for k in ['acf', 'acf_ivw', 'racf_eq', 'racf', 'racf_ivw', 'racf_orc', 'c_r2i_press', 'a_press',
                                 'A', 'c_a2'] for e in (71, 72, 73, 74)] + ['A', 'c_a2', 'F'] if t == T - 1 else [])))
    print('    err vs mu*:', {k: round(v, 3) for k, v in log['err'].items()})
    print('    w(racf) by variant:', log['w_by_variant']['racf'], ' T2:', log['racf_diag']['T2'])

# ---- closed form vs Monte Carlo and bootstrap on a single fit ----
n, g = 300, 0.5
X = torch.randn(n, d) * 2 + 1
Btrue = 0.2 * torch.randn(d, d)
x0 = (torch.randn(4, d) * 2 + 1)
mc = []
for _ in range(2000):
    Yn = X + X @ Btrue + 0.5 + 0.3 * torch.randn(n, d)
    op = m.r2i_fit(X, Yn)[0](g)
    mc.append(m.r2i_map(op, x0))
mc = torch.stack(mc)
emp = mc.var(0).sum(1)
Yn = X + X @ Btrue + 0.5 + 0.3 * torch.randn(n, d)
cf = m._cf_var(X, Yn, g, x0)
gen = torch.Generator().manual_seed(1)
bs = []
for _ in range(200):
    r = torch.randint(n, (n,), generator=gen)
    bs.append(m.r2i_map(m.r2i_fit(X[r], Yn[r])[0](g), x0))
bs = torch.stack(bs).var(0).sum(1)
print('MC var', emp.numpy().round(4), '\nclosed', cf.numpy().round(4), '\nboot  ', bs.numpy().round(4))
ok('closed form within 20% of Monte Carlo', bool(((cf / emp - 1).abs() < 0.2).all()))
ok('bootstrap within 35% of Monte Carlo', bool(((bs / emp - 1).abs() < 0.35).all()))

# ---- fake run dir for the report tool (T = 4 tasks padded to 10 with copies) ----
import json, os, copy
out = 'fake_racf/k_cub200_224/seed1993'
os.makedirs(out, exist_ok=True)
keys = ['acf', 'acf_ivw', 'racf_eq', 'racf', 'racf_ivw', 'racf_orc', 'c_r2i_press', 'a_press', 'A', 'c_a2']
g = np.random.default_rng(0)
for t in range(10):
    L = copy.deepcopy(m.task_log[min(max(t, 1), T - 1)]) if t else {'task': 0}
    L['acc'] = {'f_orig': {'all': 90.0}, **{k + e: {'all': 80 + g.random()} for k in keys
                for e in ('', '@71', '@72', '@73', '@74')}, 'F': {'all': 85.0}}
    json.dump(L, open(f'{out}/task{t}.json', 'w'))
y = torch.randint(0, 10, (500,)).short()
torch.save({'y': y, 'preds': {k + e: torch.where(torch.rand(500) < 0.8, y, (y + 1) % 10).short()
                              for k in keys for e in ('', '@71', '@72', '@73', '@74')}}, f'{out}/preds.pt')
