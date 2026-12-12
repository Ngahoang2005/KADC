"""CPU tests of models/kadc_m2.py on a synthetic nonlinear drift: beta = 0 is ACF exactly, the weighted ridge = a
hand-built weighted least squares, weights / ESS sane."""
import sys
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, __file__.rsplit('/tools/', 1)[0])
from models.kadc import Mom  # noqa: E402
from models.kadc_acf import KADCACF  # noqa: E402
from models.kadc_m2 import KADCM2  # noqa: E402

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
b, ob, data, orig = run(KADCM2, g)
diff = max((oa[t][k][c].mean - ob[t][k][c].mean).abs().max().item() for t in range(1, T) for k in oa[t]
           for c in oa[t][k] if c < ncls * t)
ok('ACF configurations unchanged in KADCM2', diff == 0, f'max diff {diff:.2e}')
d0 = max((ob[t]['acf'][c].mean - ob[t]['m2_b0'][c].mean).abs().max().item() for t in range(1, T) for c in ob[t]['acf']
         if c < ncls * t)
d0c = max((ob[t]['acf'][c].cov - ob[t]['m2_b0'][c].cov).abs().max().item() for t in range(1, T) for c in ob[t]['acf']
          if c < ncls * t)
ok('beta = 0 is ACF bit for bit (mu, Sigma)', d0 == 0 and d0c == 0, f'{d0:.1e} {d0c:.1e}')
t = T - 1
Z, Fk = data[t]
X, Y = Fk[0], Fk[t]
w = torch.rand(X.size(0)) * 2
w = w / w.mean()
op = b.wr2i_op(X, Y, w, g)
Xa = torch.cat([X, torch.ones(X.size(0), 1)], 1)
P = torch.eye(d + 1) * g
P[-1, -1] = 0
Wd = torch.diag(w)
Bh = torch.linalg.solve(Xa.T @ Wd @ Xa / d + P, Xa.T @ Wd @ (Y - X) / d)
dh = max((op['B'] - Bh[:d]).abs().max().item(), (op['b'] - Bh[d]).abs().max().item())
ok('weighted ridge = hand weighted LS', dh < 1e-4, f'{dh:.2e}')
m = b.task_log[t]['m2']
ok('ESS(beta=0) = 1, ESS(kNN) < ESS(kernel beta=1)', all(abs(v['ess']['m2_b0'] - 1) < 1e-6 and
   v['ess']['m2_k5'] <= v['ess']['m2_k20'] + 1e-6 for v in m.values()))
D2 = torch.rand(50, 4)
wk = b.knn_weights(D2, 5)
ok('kNN weights: mean 1, support = union of the 4 x 5 nearest', abs(wk.mean().item() - 1) < 1e-6 and
   set(wk.nonzero().flatten().tolist()) == set(D2.topk(5, 0, largest=False).indices.flatten().tolist()))
print('ESS/n by source:', {v: [round(x['ess'][v], 3) for x in m.values()] for v in m[0]['ess']})
print('r_c 1st nearest (source 0):', [round(x, 2) for x in m[0]['r'][1]])
print('mu error:', {k: round(v, 3) for k, v in b.task_log[t]['err'].items()})
