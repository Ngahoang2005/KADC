"""CPU tests of models/kadc_m1.py on a synthetic nonlinear drift: ACF configurations unchanged by the subclass, the
composed chain map reproduces the chain memory (s = t-1: the chain), M1 = a hand-built residual ridge, M1 = hand-built residual ridge."""
import sys
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, __file__.rsplit('/tools/', 1)[0])
from models.kadc import Mom  # noqa: E402
from models.kadc_acf import KADCACF  # noqa: E402
from models.kadc_m1 import KADCM1  # noqa: E402

ok = lambda name, cond, extra='': print(f"{'PASS' if cond else 'FAIL'} {name} {extra}")
d, ncls, per, T = 12, 3, 60, 5


def run(cls, gfix, seed=0):
    torch.manual_seed(seed)
    W, cv = [torch.eye(d)], [torch.zeros(d)]
    for k in range(1, T):
        W.append(W[-1] @ (torch.eye(d) + 0.15 * torch.randn(d, d)))
        cv.append(cv[-1] + 0.3 * torch.randn(d))
    Q = [0.8 * torch.randn(d, d) for _ in range(T)]
    f = lambda z, k: z @ W[k] + cv[k] + (0.0 if k == 0 else 1.5) * torch.tanh(z @ Q[k])
    zmean = {c: 2 * torch.randn(d) for c in range(ncls * T)}
    zfix = {c: zmean[c] + torch.randn(400, d) for c in range(ncls * T)}
    m = object.__new__(cls)
    m.device, m.seed, m.gfix = 'cpu', 1993, gfix
    m.press_step, m.mem, m.intro, m.task_log, m.fcs, m.ops, m.cmap = {}, {}, {}, {}, {}, {}, {}
    orig = {}
    m.comp = NS(original_stats=orig, linear_stats={}, weak_nonlinear_stats={})
    cur = {}
    m._oracle_stats = lambda L, dm: {c: (f(zfix[c], cur['t']).mean(0), torch.eye(d)) for c in range(L._known_classes)}
    m._ca = lambda fc, st, seed: dict(st)
    out, data = {}, {}
    for t in range(T):
        cur['t'] = t
        cls_ = list(range(ncls * t, ncls * (t + 1)))
        for c in cls_:
            F = f(zfix[c], t)
            orig[c] = Mom(F.mean(0), torch.cov(F.T))
        Z = torch.cat([zmean[c] + torch.randn(per, d) for c in cls_])
        Y = torch.cat([torch.full((per,), c) for c in cls_])
        m.keys = list(range(t - 1)) if t > 0 else []
        buf = {'idx': [torch.arange(Z.size(0))], 'fb': [f(Z, max(t - 1, 0))], 'fa': [f(Z, t)], 'y': [Y]}
        for k in m.keys:
            buf[k] = [f(Z, k)]
        m._buf = buf
        L = NS(_cur_task=t, _known_classes=ncls * t, _total_classes=ncls * (t + 1), _network=NS(fc=None))
        m._process(L, NS(nb_tasks=T))
        out[t] = {k: v for k, v in m.fcs.items() if '@' not in k}
        data[t] = (Z, {k: f(Z, k) for k in range(t + 1)})
    return m, out, data, orig


g = 1.0
a, oa, _, _ = run(KADCACF, g)
b, ob, data, orig = run(KADCM1, g)
diff = max((oa[t][k][c].mean - ob[t][k][c].mean).abs().max().item() for t in range(1, T) for k in oa[t] if k in ob[t]
           for c in oa[t][k] if c < ncls * t)
ok('ACF configurations unchanged in KADCM1', diff == 0, f'max diff {diff:.2e}')
t = T - 1
old = list(range(ncls * t))
dc = max((orig[c].mean @ b.cmap[b.intro[c]][0] + b.cmap[b.intro[c]][1]
            - ob[t]['c_r2i_press'][c].mean).abs().max().item() for c in old)
ok('composed chain map = chain memory', dc < 1e-3, f'max diff {dc:.2e}')
dm = max((ob[t]['m1'][c].mean - ob[t]['c_r2i_press'][c].mean).abs().max().item() for c in old if b.intro[c] == t - 1)
ok('s = t-1: m1 = chain', dm < 1e-4, f'{dm:.2e}')
c0 = next(c for c in old if b.intro[c] == 0)
Z, Fk = data[t]
A, a0 = b.cmap[0]
X, Yt = Fk[0], Fk[t]
Rr = Yt - (X @ A + a0)
Xa = torch.cat([X, torch.ones(X.size(0), 1)], 1)
P = torch.eye(d + 1) * g * 1.0
P[-1, -1] = 0
Bh = torch.linalg.solve(Xa.T @ Xa / d + P, Xa.T @ Rr / d)  # ridge on u = f / sqrt(d): same B, b
hand = orig[c0].mean @ (A + Bh[:d]) + a0 + Bh[d]
dh = (hand - ob[t]['m1'][c0].mean).abs().max().item()
ok('m1 = hand residual ridge', dh < 1e-3 * hand.abs().max().item(), f'{dh:.2e}')
print('mu error (task', t, '):', {k: round(v, 3) for k, v in b.task_log[t]['err'].items()})
