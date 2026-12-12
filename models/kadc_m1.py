"""KADC M1 (post-hoc): Chain-Residual Anchor, on top of ACF (models/kadc_acf.py).

The anchor of an old class c (task s) learns a correction on the chain instead of an independent map:
  E_{s->t}(x) = C_{s->t}(x) + x B_s + b_s,
C_{s->t} = the composed affine step maps s -> t (x A + a), B_s, b_s = ridge on D_t towards 0 with an unpenalised
intercept, target the chain residual f_t(D_t) - C_{s->t}(f_s(D_t)), same gamma as the maps (--rf_gamma, else PRESS).
Per SVD direction j the correction is kept by s_j^2 / (s_j^2 + gamma): directions covered by D_t follow the anchor,
the others keep the chain. The map stays affine, so Sigma -> (A + B)^T Sigma (A + B) + 1e-2 I.
For s = t-1 the chain is the step map fitted on the same D_t, so the residual anchor is the chain itself (B = 0).
Configurations (plus those of ACF): 'm1_mix' = (residual anchor + chain) / 2, 'm1' = residual anchor alone.
"""
import torch

from models.kadc import Mom
from models.kadc_acf import KADCACF


class KADCM1(KADCACF):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.cmap = {}  # s -> (A, a): composed chain map from theta_s to theta_{t-1}, x -> x A + a

    def _extra_cfgs(self, t, old, Xs, Fn, ops, gs, chain, orig):
        step = ops[t - 1]
        dev = step['B'].device
        d = step['B'].size(0)
        I = torch.eye(d, device=dev)
        S = I + step['B']
        cm = {s: (I, torch.zeros(d, device=dev)) if s == t - 1 else self.cmap[s] for s in range(t)}
        cm = {s: (A @ S, a @ S + step['b']) for s, (A, a) in cm.items()}  # theta_s -> theta_t
        self.cmap = cm
        res = {}
        for s in range(t):
            A, a = cm[s]
            if s == t - 1:
                res[s] = (A, a)
                continue
            X = Xs[s].to(dev)
            of, _ = self.r2i_fit(X, Fn.to(dev) - (X @ A + a) + X)  # r2i_fit's target is Y - X = chain residual
            op = of(gs[s])
            res[s] = (A + op['B'], a + op['b'])

        def apply(M, a, g):
            return Mom(g.mean.to(dev) @ M + a, M.T @ g.cov.to(dev) @ M + 1e-2 * torch.eye(d, device=dev))

        m1 = {c: apply(*res[self.intro[c]], orig[c]) for c in old}

        def mix(c):
            r, h = m1[c], chain[c]
            return Mom((r.mean + h.mean) / 2, (r.cov + h.cov) / 2)  # Mom keeps both on the CPU
        return {'m1_mix': lambda: {c: mix(c) for c in old}, 'm1': lambda: m1}
