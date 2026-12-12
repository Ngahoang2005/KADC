"""CPU tests of models/kadc_rf.py on a synthetic nonlinear drift: filter = hand recursion, Proposition 2 (unrolled
mixture of all jumps), ACF baseline, closed-form variance / cross-covariance vs Monte Carlo."""
import math
import sys
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, __file__.rsplit('/tools/', 1)[0])
from models.kadc import Mom, PRESS_GRID  # noqa: E402
from models.kadc_rf import KADCRF  # noqa: E402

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

m = object.__new__(KADCRF)
m.device, m.seed, m.lam = 'cpu', 1993, 0.5
m.rule = {'rf': 1.0, 'rf_prec': 0.5, 'rf_ivw': 0.0}
m.st, m.intro, m.task_log, m.fcs, m.ops = {}, {}, {}, {}, {}
orig = {}
m.comp = NS(original_stats=orig, linear_stats={}, weak_nonlinear_stats={})
cur = {}
m._oracle_stats = lambda L, dm: {c: (f(zfix[c], cur['t']).mean(0), torch.eye(d)) for c in range(L._known_classes)}
m._ca = lambda fc, st, seed: dict(st)
E_ = {}  # E_[(k, t)]: map fitted at task t from theta_k to theta_t
hand = {}
for t in range(T):
    cur['t'] = t
    cls = list(range(ncls * t, ncls * (t + 1)))
    for c in cls:
        F = f(zfix[c], t)
        orig[c] = Mom(F.mean(0), torch.cov(F.T))
    Z = torch.cat([zmean[c] + torch.randn(per, d) for c in cls])
    Y = torch.cat([torch.full((per,), c) for c in cls])
    m.keys = list(range(t - 1)) if t > 0 else []
    buf = {'idx': [torch.arange(Z.size(0))], 'fb': [f(Z, max(t - 1, 0))], 'fa': [f(Z, t)], 'y': [Y]}
    for k in m.keys:
        buf[k] = [f(Z, k)]
    m._buf = buf
    L = NS(_cur_task=t, _known_classes=ncls * t, _total_classes=ncls * (t + 1), _network=NS(fc=None))
    m._process(L, NS(nb_tasks=T))
    if t == 0:
        hand = {c: orig[c].mean for c in cls}
        continue
    for k in range(t):
        of, pr = m.r2i_fit(f(Z, k), f(Z, t))
        E_[(k, t)] = of(m._argmin(pr, PRESS_GRID)[0])
    old = list(range(ncls * t))
    mp = lambda op, x: m.r2i_map(op, x[None])[0]
    hand = {c: (mp(E_[(t - 1, t)], hand[c]) if m.intro[c] == t - 1 else
                0.5 * mp(E_[(t - 1, t)], hand[c]) + 0.5 * mp(E_[(m.intro[c], t)], orig[c].mean)) for c in old}
    rf = m.fcs['rf']
    hand_next = {**hand, **{c: orig[c].mean for c in cls}}
    ok(f't={t} rf = hand recursion (g = 1/2)', max((rf[c].mean - hand[c]).abs().max().item() for c in old) < 1e-4)
    # Proposition 2: sum_k omega_k chain_{k->t} o E_{s->k}(mu^(s)), k = s+1..t
    err = 0.0
    for c in old:
        s = m.intro[c]
        n = t - s
        om = {k: 2.0 ** -(t - k + 1) for k in range(s + 2, t + 1)}
        om[s + 1] = 2.0 ** -(n - 1)
        x = 0
        for k, w in om.items():
            y = mp(E_[(s, k)], orig[c].mean)
            for j in range(k + 1, t + 1):
                y = mp(E_[(j - 1, j)], y)
            x = x + w * y
        err = max(err, (x - rf[c].mean).abs().max().item())
        assert abs(sum(om.values()) - 1) < 1e-12
    ok(f't={t} Proposition 2 unroll = rf', err < 1e-4, f'{err:.1e}')
    R = m.last_res
    nd = torch.tensor([m.intro[c] != t - 1 for c in old])
    ok(f't={t} rf_prec g = 1/4 + g_prec/2, in [0,1]',
       torch.allclose(R['rf_prec']['g'][nd], 0.25 + 0.5 * R['rf_prec']['g_prec'][nd]) and
       bool(((R['rf_prec']['g'] >= 0) & (R['rf_prec']['g'] <= 1)).all()))
    hand = hand_next
    ok(f't={t} V >= 0', all(v[1] >= -1e-9 for st in m.st.values() for v in st.values()))
    print('   err', {k: round(v, 3) for k, v in m.task_log[t]['err'].items()}, 'T1', m.task_log[t]['rf_diag']['T1'])
ok('CA configs at last task', sorted(m.fcs) == sorted(
    [f'{k}{e}' for k in ('rf', 'rf_prec', 'rf_ivw', 'acf', 'c_r2i_press', 'a_press', 'A', 'c_a2')
     for e in ('', '@71', '@72', '@73', '@74')] + ['F']))

# closed form vs Monte Carlo: variance of each fit and cross-covariance of two fits on the same D (same noise)
n, g = 300, 0.5
X1, X2 = torch.randn(n, d) * 2 + 1, None
X2 = X1 @ (torch.eye(d) + 0.3 * torch.randn(d, d)) + 0.2 * torch.randn(n, d)
Bt = 0.2 * torch.randn(d, d)
xa, xb = torch.randn(4, d) * 2 + 1, torch.randn(4, d) * 2 + 1
P1, P2 = [], []
for _ in range(3000):
    Yn = X1 + X1 @ Bt + 0.5 + 0.3 * torch.randn(n, d)
    P1.append(m.r2i_map(m.r2i_fit(X1, Yn)[0](g), xa))
    P2.append(m.r2i_map(m.r2i_fit(X2, Yn)[0](g), xb))
P1, P2 = torch.stack(P1).double(), torch.stack(P2).double()
v1 = P1.var(0).sum(1)
k12 = ((P1 - P1.mean(0)) * (P2 - P2.mean(0))).sum((0, 2)) / (P1.size(0) - 1)
Yn = X1 + X1 @ Bt + 0.5 + 0.3 * torch.randn(n, d)
F1, F2 = m._cf_fit(X1, Yn, g), m._cf_fit(X2, Yn, g)
z1, z2 = m._cf_z(F1, xa), m._cf_z(F2, xb)
cv1, ck = m._cf_var(F1, z1), m._cf_cross(F1, z1, F2, z2)
print('MC v', v1.numpy().round(4), 'cf', cv1.numpy().round(4))
print('MC k', k12.numpy().round(4), 'cf', ck.numpy().round(4))
ok('closed-form v within 20% of MC', bool(((cv1 / v1 - 1).abs() < 0.2).all()))
ok('closed-form k within 25% of MC (rel. to sqrt(v1 v2))',
   bool(((ck - k12).abs() / (v1 * P2.var(0).sum(1)).sqrt() < 0.25).all()))
