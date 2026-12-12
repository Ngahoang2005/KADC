"""KADC M2 (post-hoc): ACF (models/kadc_acf.py) with a weighted anchor; the chain, the 1/2-1/2 mix, the transport
of (mu, Sigma) and CA are unchanged.

The anchor E_{s->t} is the ridge of ACF (towards I, unpenalised intercept, same gamma) fitted with a weight per image
of D_t by its closeness to the old classes C_s, measured in theta_s with their original statistics (no transport):
  k_ic = exp(-||x_i - mu_c||^2 / h_c), h_c = median_j ||x_j - mu_c||^2   (x = f_theta_s(D_t))
  p_ic = k_ic / sum_j k_jc,  w~_i = sum_c p_ic scaled to mean 1,  w_i = (1 - beta) + beta w~_i.
Weighted centring, rows scaled by sqrt(w), the same SVD solution; mean(w) = 1 keeps the scale of gamma. beta = 0 is
ACF bit for bit. The source s = t-1 is weighted too (its anchor then differs from the step map of the chain).
Configurations (plus those of ACF): 'm2_b<beta>' = (kernel-weighted anchor + chain) / 2 for beta in BETAS, and
'm2_k<k>' = the same with kNN weights (each old class gives 1/k to its k nearest images of D_t) at beta = KNN_BETA.
Logged per task and source: ESS / n of every w, quantiles of w~, and per old class r_c = squared distance from mu_c to
its 1st / 10th / 30th nearest image of D_t over tr(Sigma_c) (the expected value for the class's own images is 1).
"""
import logging
import math

import torch

from models.kadc import Mom
from models.kadc_acf import KADCACF

BETAS = (0.0, 1.0)  # kernel weights (0: the ACF gate)
KNN = (5, 10, 20)  # kNN weights at beta = KNN_BETA
KNN_BETA = 0.5
RANKS = (1, 10, 30)  # r_c = d^2(mu_c, k-th nearest image of D_t) / tr(Sigma_c)


class KADCM2(KADCACF):
    def wr2i_op(self, Xr, Yr, w, g):
        """r2i_fit at gamma g with weights w (mean 1); w = 1 gives r2i_fit's op exactly."""
        dev = self.device
        d = Xr.size(1)
        X, R = Xr.to(dev) / math.sqrt(d), (Yr.to(dev) - Xr.to(dev)) / math.sqrt(d)
        mx, mr = (w[:, None] * X).mean(0) / w.mean(), (w[:, None] * R).mean(0) / w.mean()
        sw = w.sqrt()[:, None]
        Xc, Rc = sw * (X - mx), sw * (R - mr)
        U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        keep = S > S[0] * 1e-6
        U, S, Vh = U[:, keep], S[keep], Vh[keep]
        B = Vh.T @ ((S / (S.pow(2) + g))[:, None] * (U.T @ Rc))
        return {'B': B, 'b': (mr - mx @ B) * math.sqrt(d), 'gamma': g}

    def m2_weights(self, X, mus):
        """w~ (mean 1) of the images X (n x d, theta_s) from the original means mus (|C_s| x d) of the classes of s."""
        D2 = torch.cdist(X, mus).pow(2)  # n x |C_s|
        K = torch.exp(-D2 / D2.median(0).values)
        wt = (K / K.sum(0)).sum(1)
        return wt / wt.mean()

    @staticmethod
    def knn_weights(D2, k):
        """w~ (mean 1): each class (column of D2) gives 1/k to each of its k nearest images."""
        idx = D2.topk(k, dim=0, largest=False).indices  # k x |C_s|
        wt = torch.zeros(D2.size(0), device=D2.device)
        wt.index_add_(0, idx.reshape(-1), torch.full((idx.numel(),), 1.0 / k, device=D2.device))
        return wt / wt.mean()

    def _extra_cfgs(self, t, old, Xs, Fn, ops, gs, chain, orig):
        dev = self.device
        log = self.task_log[t]
        log['m2'] = {}
        an = {}
        for s in range(t):
            X = Xs[s].to(dev)
            cls = [c for c in old if self.intro[c] == s]
            mus = torch.stack([orig[c].mean for c in cls]).to(dev)
            wt = self.m2_weights(X, mus)
            q = torch.quantile(wt, torch.tensor([0.1, 0.5, 0.9, 0.99], device=dev)).tolist()
            D2 = torch.cdist(X, mus).pow(2)  # n x |C_s|, theta_s
            tr = torch.stack([orig[c].cov.diagonal().sum() for c in cls]).to(dev)
            srt = D2.sort(0).values
            r = {k: (srt[min(k, X.size(0)) - 1] / tr).tolist() for k in RANKS}  # per class
            log['m2'][s] = {'wt_q10_50_90_99': q, 'wt_max': wt.max().item(), 'ess': {}, 'r': r, 'n': X.size(0)}
            ws = {f'm2_b{b:g}': (1 - b) + b * wt for b in BETAS}
            ws.update({f'm2_k{k}': (1 - KNN_BETA) + KNN_BETA * self.knn_weights(D2, k) for k in KNN})
            for v, w in ws.items():
                log['m2'][s]['ess'][v] = (w.sum().pow(2) / w.pow(2).sum()).item() / w.numel()
                op = self.wr2i_op(X, Fn, w, gs[s])
                an.setdefault(v, {}).update({c: self.r2i_apply(op, orig[c]) for c in cls})
        med = lambda k: [round(sorted(v['r'][k])[len(v['r'][k]) // 2], 2) for v in log['m2'].values()]
        logging.info(f'[KADC-M2] task {t}: median r_c (1st / 10th / 30th nearest) by source = {med(1)} / {med(10)} / '
                     f'{med(30)}; ESS/n by source: ' + ', '.join(
                         f'{v}={[round(m["ess"][v], 2) for m in log["m2"].values()]}' for v in an))

        def mix(a, h):
            return Mom((a.mean + h.mean) / 2, (a.cov + h.cov) / 2)
        return {v: (lambda v=v: {c: mix(an[v][c], chain[c]) for c in old}) for v in an}
