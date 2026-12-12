"""CPU tests of the --kadc_b_base baselines in models/kadc_b.py (KADCB._baselines): SDC moves a mean by a constant
drift, LDC is exact on an affine drift and chains, B3 on the SLDC maps has t - s paths whose pure chain is SLDC-beta_1
and whose anchor is the direct beta_1 map; the beta_2 paths use the step operator SLDC just used."""
import sys
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit('/tools/', 1)[0])
from models.kadc import Mom  # noqa: E402
from models.kadc_b import KADCB, Mix  # noqa: E402

ok = lambda name, cond, extra='': print(f"{'PASS' if cond else 'FAIL'} {name} {extra}")
d, ncls, n, T = 8, 2, 300, 5
torch.manual_seed(0)


class Op(torch.nn.Module):  # stand-in for the beta_2 operator: x -> x A (rows of A are unit-norm-ish)
    def __init__(self, A):
        super().__init__()
        self.A = A

    def forward(self, x):
        return x @ self.A


def make():
    m = object.__new__(KADCB)
    m.device, m.seed, m.intro = 'cpu', 1993, {}
    m.bl = {'sdc': {}, 'ldc': {}, 'b3_sl1': {}, 'b3_sl2': {}}
    fits = []

    def opt(Xb, Xa):  # least-squares operator on the normalised features, as a deterministic beta_2 stand-in
        X, Y = F.normalize(Xb, dim=1), F.normalize(Xa, dim=1)
        A = torch.linalg.lstsq(X, Y).solution
        fits.append(A)
        return Op(A), (0.0, 0.0, 1.0)
    m.comp = NS(gamma_1=1e-4, alpha_t=1.0, cached_Z=torch.randn(4000, d), optimize_nonlinear_transform=opt)
    return m, fits


# ---- affine drift f_k(x) = x A_k + b_k: SDC (constant part), LDC (exact), B3 on the beta_1 maps ----
A = [torch.eye(d)] + [torch.eye(d) + 0.1 * torch.randn(d, d) for _ in range(T - 1)]
b = [torch.zeros(d)] + [0.5 * torch.randn(d) for _ in range(T - 1)]
P, c = [torch.eye(d)], [torch.zeros(d)]  # cumulative map from the task-0 space: f_k(z) = z P_k + c_k
for k in range(1, T):
    P.append(P[-1] @ A[k])
    c.append(c[-1] @ A[k] + b[k])
f = lambda z, k: z @ P[k] + c[k]
m, fits = make()
orig, mu_true = {}, {}
Z = 3 + torch.randn(n, d)
for t in range(T):
    for j in range(ncls):
        cl = ncls * t + j
        m.intro[cl] = t
        x = f(3 + torch.randn(400, d), t)
        orig[cl] = Mom(x.mean(0), torch.cov(x.T))
        mu_true[cl] = (t, x.mean(0))
    if t == 0:
        continue
    old = list(range(ncls * t))
    Xs = {k: f(Z, k) for k in range(t)}
    Fn = f(Z, t)
    m.comp.last_alpha2 = m.comp.optimize_nonlinear_transform(Xs[t - 1], Fn)
    cf = m._baselines(t, old, Xs, Fn, orig)
    st = {k: v() for k, v in cf.items()}
# LDC exact on an affine drift: the class mean pushed through every step
e_ldc = max((st['ldc'][cl].mean - ((mu_true[cl][1] - c[mu_true[cl][0]]) @ torch.linalg.inv(P[mu_true[cl][0]]) @ P[T - 1]
                                   + c[T - 1])).abs().max().item() for cl in old)
ok('LDC exact on an affine drift (chained over tasks)', e_ldc < 1e-3, f'{e_ldc:.1e}')
ok('b3_sl1 / b3_sl2: t - s paths per class', all(len(m.bl[v][cl]) == T - 1 - m.intro[cl] for v in ('b3_sl1', 'b3_sl2')
                                                  for cl in old))
ok('b3_sl1 is the uniform mixture of its paths', all(isinstance(st['b3_sl1'][cl], Mix) for cl in old))
# the beta_2 anchor maps are refitted from each source task, the step map is the one SLDC used
ok('b3_sl2: one beta_2 fit per source task older than t-1 (+ the step)', len(fits) == (T - 1) + sum(t - 1 for t in range(1, T)),
   f'{len(fits)}')


# ---- SDC: a constant drift v moves every mean by exactly v; covariance kept ----
m, _ = make()
v = torch.randn(d)
X0 = 3 + torch.randn(n, d)
m.intro = {0: 0, 1: 0}
o = {0: Mom(X0[:150].mean(0), torch.eye(d)), 1: Mom(X0[150:].mean(0), 2 * torch.eye(d))}
m.comp.last_alpha2 = m.comp.optimize_nonlinear_transform(X0, X0 + v)
st = {k: g() for k, g in m._baselines(1, [0, 1], {0: X0}, X0 + v, o).items()}
e = max((st['sdc'][k].mean - o[k].mean - v).abs().max().item() for k in (0, 1))
ok('SDC: constant drift moves the mean by it', e < 1e-5, f'{e:.1e}')
ok('SDC keeps the covariance', (st['sdc'][1].cov - o[1].cov).abs().max().item() == 0)


# ---- B3 on the beta_1 maps: path k = s+1 = SLDC beta_1 chain, path k = t = direct beta_1 map ----
m, _ = make()
m.intro = {0: 0, 1: 0}
o = {0: Mom(torch.randn(d) + 3, torch.eye(d)), 1: Mom(torch.randn(d) + 3, torch.eye(d))}
Fk = [3 + torch.randn(n, d)]
Fk.append(Fk[0] @ (torch.eye(d) + 0.1 * torch.randn(d, d)) + 0.2 * torch.tanh(Fk[0]))
Fk.append(Fk[1] @ (torch.eye(d) + 0.1 * torch.randn(d, d)) + 0.2 * torch.tanh(Fk[1]))
for t in (1, 2):
    m.comp.last_alpha2 = m.comp.optimize_nonlinear_transform(Fk[t - 1], Fk[t])
    m._baselines(t, [0, 1], {k: Fk[k] for k in range(t)}, Fk[t], o)
W01, W12, W02 = m._sl1_fit(Fk[0], Fk[1]), m._sl1_fit(Fk[1], Fk[2]), m._sl1_fit(Fk[0], Fk[2])
chain = m._lin(W12, m._lin(W01, o[0]))
anch = m._lin(W02, o[0])
P0 = m.bl['b3_sl1'][0]
e1 = (P0[1].mean - chain.mean).abs().max().item(), (P0[1].cov - chain.cov).abs().max().item()
e2 = (P0[2].mean - anch.mean).abs().max().item()
ok('b3_sl1: path k = s+1 is the beta_1 chain (mean, cov)', max(e1) < 1e-4, f'{e1[0]:.1e} {e1[1]:.1e}')
ok('b3_sl1: path k = t is the direct beta_1 map', e2 < 1e-5, f'{e2:.1e}')
X, Y = F.normalize(Fk[0], dim=1), F.normalize(Fk[1], dim=1)
Wr = torch.linalg.solve(X.T @ X + 1e-4 * torch.eye(d), X.T @ Y)
w = torch.exp(torch.tensor(-n / d)).item()
ok('beta_1 map = sldc_modules formula', (W01 - ((1 - w) * Wr + w * torch.eye(d))).abs().max().item() < 1e-5)
