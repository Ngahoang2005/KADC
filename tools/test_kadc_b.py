"""CPU tests of models/kadc_b.py on a synthetic nonlinear drift: ACF unchanged, b1 moments = acf_mixcov, B3 paths
(k = s+1 is the chain, k = t the anchor), Bures-Wasserstein / log-Euclid means on commuting matrices."""
import sys
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, __file__.rsplit('/tools/', 1)[0])
from models.kadc import Mom  # noqa: E402
from models.kadc_acf import KADCACF  # noqa: E402
from models.kadc_b import KADCB, Mix, bw_mid, le_mean  # noqa: E402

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
    m.press_step, m.mem, m.intro, m.task_log, m.fcs, m.ops, m.paths = {}, {}, {}, {}, {}, {}, {}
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
b, ob, data, orig = run(KADCB, g)
t = T - 1
diff = max((oa[t][k][c].mean - ob[t][k][c].mean).abs().max().item() for k in oa[t] for c in oa[t][k] if c < ncls * t)
ok('ACF configurations unchanged in KADCB', diff == 0, f'{diff:.1e}')
old = [c for c in ob[t]['acf'] if c < ncls * t]
dm = max((ob[t]['b1'][c].mean - ob[t]['acf'][c].mean).abs().max().item() for c in old)
dc = max((ob[t]['b1'][c].cov - ob[t]['acf_mixcov'][c].cov).abs().max().item() for c in old)
ok('b1: mean = acf, covariance = acf_mixcov', dm < 1e-5 and dc < 1e-4, f'{dm:.1e} {dc:.1e}')
ok('b3: t - s paths per class', all(len(b.paths[c]) == t - b.intro[c] for c in old))
c0 = next(c for c in old if b.intro[c] == 0)
dch = (b.paths[c0][1].mean - ob[t]['c_r2i_press'][c0].mean).abs().max().item()
dan = (b.paths[c0][t].mean - ob[t]['a_press'][c0].mean).abs().max().item()
ok('b3: path k = s+1 is the chain, k = t the anchor', dch < 1e-4 and dan < 1e-6, f'{dch:.1e} {dan:.1e}')
D0, D1 = torch.diag(torch.tensor([1., 4., 9.])), torch.diag(torch.tensor([9., 1., 4.]))
Q, _ = torch.linalg.qr(torch.randn(3, 3))
S0, S1 = Q @ D0 @ Q.T, Q @ D1 @ Q.T
e_bw = (bw_mid(S0.double(), S1.double()).float() - Q @ torch.diag(((D0.diag().sqrt() + D1.diag().sqrt()) / 2) ** 2) @ Q.T).abs().max().item()
e_le = (le_mean(S0.double(), S1.double()).float() - Q @ torch.diag((D0.diag() * D1.diag()).sqrt()) @ Q.T).abs().max().item()
ok('Bures-Wasserstein / log-Euclid means on commuting matrices', e_bw < 1e-4 and e_le < 1e-4, f'{e_bw:.1e} {e_le:.1e}')
S2 = torch.randn(3, 3); S2 = S2 @ S2.T + 0.1 * torch.eye(3)
M = bw_mid(S0.double(), S2.double())
r = lambda A, B: torch.trace(A + B - 2 * torch.linalg.eigvalsh(torch.linalg.cholesky(A).T @ B @ torch.linalg.cholesky(A)).clamp_min(0).sqrt().sum() * torch.eye(1, dtype=A.dtype)[0, 0] / 3 * torch.eye(3, dtype=A.dtype))
from scipy.linalg import sqrtm
W2 = lambda A, B: (torch.trace(A) + torch.trace(B) - 2 * float(sqrtm(sqrtm(A.numpy()) @ B.numpy() @ sqrtm(A.numpy())).real.trace())).item()
w0, w1, w01 = W2(S0.double(), M), W2(M, S2.double()), W2(S0.double(), S2.double())
ok('BW midpoint: W2(S0, M) = W2(M, S2) = W2(S0, S2) / 4', abs(w0 - w01 / 4) < 1e-4 and abs(w1 - w01 / 4) < 1e-4, f'{w0:.4f} {w1:.4f} {w01 / 4:.4f}')
Sx = Q @ torch.diag(torch.tensor([1e-2, 1., 1e3])) @ Q.T
ok('log-Euclid / BW mean of (S, S) = S with eigenvalues below 1', all(
    (f(Sx.double(), Sx.double()).float() - Sx).abs().max().item() < 1e-3 for f in (le_mean, bw_mid)))
print('mu error:', {k: round(v, 3) for k, v in b.task_log[t]['err'].items()})

# weighted B3 variants
c1 = [c for c in old if t - b.intro[c] >= 3][0]
x = Mix(list(b.paths[c1].values()))
ok('Mix uniform split = tensor_split', x.split(1000) == [z.size(0) for z in torch.tensor_split(torch.zeros(1000), len(x.parts))])
an = ob[t]['b3_anc'][c1]
ok('b3_anc weight 1/2 on the anchor', abs(an.w[-1].item() - 0.5) < 1e-6 and list(b.paths[c1])[-1] == t)
c2 = [c for c in old if t - b.intro[c] == 2][0]
ok('b3_anc = acf mean when two paths', (ob[t]['b3_anc'][c2].mean - ob[t]['acf'][c2].mean).abs().max().item() < 1e-5)
iv = ob[t]['b3_ivw'][c1]
ok('b3_ivw weights positive, sum 1', bool((iv.w > 0).all()) and abs(iv.w.sum().item() - 1) < 1e-6, iv.w.tolist())
ok('b3_acfcov cov = acf cov', (ob[t]['b3_acfcov'][c1].cov - ob[t]['acf'][c1].cov).abs().max().item() < 1e-5)

# b3_anc ablations
ok('b3_anc_mom: moments of b3_anc', (ob[t]['b3_anc_mom'][c1].cov - ob[t]['b3_anc'][c1].cov).abs().max().item() < 1e-5)
ok('b3_anc_acfcov: b3_anc mean, acf cov', (ob[t]['b3_anc_acfcov'][c1].mean - ob[t]['b3_anc'][c1].mean).abs().max().item() < 1e-6
   and (ob[t]['b3_anc_acfcov'][c1].cov - ob[t]['acf'][c1].cov).abs().max().item() < 1e-5)
ok('b3_anc33 / 67 anchor weight', abs(ob[t]['b3_anc33'][c1].w[-1].item() - 1 / 3) < 1e-6 and abs(ob[t]['b3_anc67'][c1].w[-1].item() - 2 / 3) < 1e-6)
c0 = [c for c in old if b.intro[c] == 0][0]
ok('near3 / far3: 3 paths, anchor kept', len(ob[t]['b3_anc_near3'][c0].parts) == 3 and len(ob[t]['b3_anc_far3'][c0].parts) == 3
   and ob[t]['b3_anc_far3'][c0].parts[0] is b.paths[c0][1] and ob[t]['b3_anc_near3'][c0].parts[-1] is b.paths[c0][t])
ok('b3_anc ablations = acf mean for two paths', all((ob[t][v][c2].mean - ob[t]['acf'][c2].mean).abs().max().item() < 1e-5
   for v in ('b3_anc_mom', 'b3_anc_near3', 'b3_anc_far3')))
