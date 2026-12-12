"""KADC B1-B3 (post-hoc): variants of ACF (models/kadc_acf.py, fixed gamma via --rf_gamma) that change how the chain
and anchor estimates of an old class are combined for CA. The chain, the anchor maps and CA are unchanged.

  b1        linear opinion pool: CA samples from 1/2 N(mu_ch, S_ch) + 1/2 N(mu_an, S_an) (same mean as ACF, covariance
            ACF + delta delta^T / 4; 'acf_mixcov' of ACF is the Gaussian with these moments).
  b2_bw     Bures-Wasserstein barycenter of the two covariances (midpoint of the geodesic), mean as ACF.
  b2_le     log-Euclidean mean of the two covariances, mean as ACF.
  b2_bw_dd  b2_bw + delta delta^T / 4.
  b3        pool over all horizons: paths "anchor s -> k, then chain k -> t" for k = s+1..t (k = s+1 is the pure chain,
            k = t the anchor), CA samples from the uniform mixture of the path Gaussians.
  b3_mom    the Gaussian with the moments of the b3 mixture.
  b3_ivw    b3 with path weights 1 / V_k, V_k = PRESS of the edge s -> k (at task k) + PRESS of the steps k+1..t.
  b3_anc    b3 with weight 1/2 on the anchor (k = t) and 1/2 shared by the other paths (ACF when t - s <= 2).
  b3_acfcov the mean of the b3 mixture with the ACF covariance (is the b3 gain in mu or in Sigma?).
  b3_anc_*  ablations of b3_anc: _mom / _acfcov as above, 33 / 67 anchor weight 1/3 / 2/3, _near3 / _far3 keep the
            anchor and the two paths with the shortest / longest chain tail.
With --kadc_b_base, baselines on the same backbone, CA and data (all post-hoc, no old data):
  sdc       SDC (Yu et al. 2020): each old class mean is shifted by the drift of the current data between the
            previous and the current model, weighted by exp(-||x/|x| - mu/|mu|||^2 / (2 sigma^2)), sigma = 0.3 on the
            normalised features; the covariance is kept.
  ldc       LDC (Gomez-Villa et al. 2024): a linear projector previous -> current model fitted on the current data
            (least squares with bias, the solution its SGD training converges to), chained over the tasks.
  b3_sl1    B3 with the SLDC beta_1 maps (linear, identity-shrunk) instead of the C1 maps: every path "anchor s -> k,
            then chain k -> t"; the pure chain is SLDC-beta_1 itself.
  b3_sl2    B3 with the SLDC beta_2 maps (weakly nonlinear, sample-based transport); the pure chain is SLDC-beta_2.
At the last task two diagnostics locate the remaining gap to the oracle: 'dg_mu_orc' (oracle mean, ACF covariance)
and 'dg_cov_orc' (ACF mean, oracle covariance).
"""
import math

import torch
import torch.nn.functional as F

from models.kadc import Mom, _chol
from models.kadc_acf import KADCACF
from models.lbr import _slice_cached, CA_SAMPLES


class Mix:
    """A mixture of Gaussians for CA (uniform unless weights w); mean / cov are its moments (used by the error logs)."""

    def __init__(self, parts, w=None):
        self.parts = parts
        self.w = torch.full((len(parts),), 1 / len(parts)) if w is None else torch.as_tensor(w, dtype=torch.float) / sum(w)
        ms = torch.stack([p.mean for p in parts])
        self.mean = self.w @ ms
        dm = (ms - self.mean) * self.w.sqrt()[:, None]
        self.cov = torch.einsum('k,kij->ij', self.w, torch.stack([p.cov for p in parts])) + dm.T @ dm

    def split(self, n):
        """Numbers of draws per part (sum n), by largest remainder."""
        x = self.w * n
        k = x.floor().long()
        k[torch.argsort(x - k, descending=True, stable=True)[:n - int(k.sum())]] += 1
        return k.tolist()


def _sym_fn(S, fn, pos=True):
    """fn of a symmetric matrix through its eigenvalues (clamped at 1e-10 when fn needs them positive)."""
    e, V = torch.linalg.eigh(S)
    return (V * fn(e.clamp_min(1e-10) if pos else e)) @ V.T


def bw_mid(S0, S1):
    """Midpoint of the Bures-Wasserstein geodesic: ((I + T) / 2) S0 ((I + T) / 2), T the OT map from S0 to S1."""
    r = _sym_fn(S0, torch.sqrt)
    ri = _sym_fn(S0, torch.rsqrt)
    T = ri @ _sym_fn(r @ S1 @ r, torch.sqrt) @ ri
    T = (T + T.T) / 2
    A = (torch.eye(S0.size(0), device=S0.device, dtype=S0.dtype) + T) / 2
    return A @ S0 @ A


def le_mean(S0, S1):
    return _sym_fn((_sym_fn(S0, torch.log) + _sym_fn(S1, torch.log)) / 2, torch.exp, pos=False)


class KADCB(KADCACF):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.paths = {}  # class -> {k: Mom}: anchor s -> k, then chain k -> current task
        self.lite = bool((k.get('args') or a[0]).get('kadc_b_lite'))
        self.base = bool((k.get('args') or a[0]).get('kadc_b_base'))
        self.bl = {'sdc': {}, 'ldc': {}, 'b3_sl1': {}, 'b3_sl2': {}}  # class -> Mom (sdc, ldc) or {k: Mom} (b3_sl*)

    def _extra_cfgs(self, t, old, Xs, Fn, ops, gs, chain, orig):
        dev = self.device
        anch = {c: self.r2i_apply(ops[self.intro[c]], orig[c]) for c in old}  # = 'a_press' of ACF
        for c in old:  # B3 paths: propagate the old ones by the step map, add k = t (the anchor)
            P = {k: self.r2i_apply(ops[t - 1], g) for k, g in self.paths.get(c, {}).items()}
            P[t] = anch[c]
            if self.intro[c] == t - 1:
                P = {t: anch[c]}  # the only path (anchor = step map = chain)
            self.paths[c] = {k: Mom(g.mean.cpu(), g.cov.cpu()) for k, g in P.items()}  # CPU: ~1900 paths at 20 tasks
        cache = {}

        def parts(c):
            return Mom(chain[c].mean, chain[c].cov), Mom(anch[c].mean, anch[c].cov)

        def cov_mix(c, fn, dd=False):
            key = (c, fn.__name__)
            if key not in cache:
                h, a = parts(c)
                cache[key] = fn(h.cov.to(dev).double(), a.cov.to(dev).double()).float().cpu()
            cov = cache[key]
            m = (chain[c].mean + anch[c].mean) / 2
            if dd:
                dl = (anch[c].mean - chain[c].mean)[:, None]
                cov = cov + 0.25 * dl @ dl.T
            return Mom(m, cov)

        def path_w(c, kind):
            s, ks = self.intro[c], list(self.paths[c])
            if kind == 'anc':
                return [1.0] if len(ks) == 1 else [0.5 if k == t else 0.5 / (len(ks) - 1) for k in ks]
            pe = getattr(self, 'press_edge', {})
            return [1 / (pe[k][s] + sum(self.press_step[j] for j in range(k + 1, t + 1))) for k in ks]

        def b3w(c, kind):
            return Mix(list(self.paths[c].values()), path_w(c, kind))

        def anc(c, wa=0.5, keep=None):
            """Anchor (k = t) weight wa, the other kept paths share 1 - wa; keep(k, s) selects the non-anchor paths."""
            s, P = self.intro[c], self.paths[c]
            ks = [k for k in P if k == t or keep is None or keep(k, s)]
            if len(ks) == 1:
                return Mix([P[t]])
            return Mix([P[k] for k in ks], [wa if k == t else (1 - wa) / (len(ks) - 1) for k in ks])

        cfgs = {'b1': lambda: {c: Mix(parts(c)) for c in old},
                'b2_bw': lambda: {c: cov_mix(c, bw_mid) for c in old},
                'b2_le': lambda: {c: cov_mix(c, le_mean) for c in old},
                'b2_bw_dd': lambda: {c: cov_mix(c, bw_mid, True) for c in old},
                'b3': lambda: {c: Mix(list(self.paths[c].values())) for c in old},
                'b3_mom': lambda: {c: (lambda x: Mom(x.mean, x.cov))(Mix(list(self.paths[c].values()))) for c in old},
                'b3_ivw': lambda: {c: b3w(c, 'ivw') for c in old},
                'b3_anc': lambda: {c: b3w(c, 'anc') for c in old},
                'b3_acfcov': lambda: {c: Mom(Mix(list(self.paths[c].values())).mean,
                                             (chain[c].cov + anch[c].cov) / 2) for c in old},
                # ablations of b3_anc: Gaussian with its moments, its mean with the ACF covariance, anchor weight,
                # paths kept (near: k >= t-2, the shortest chain tails; far: k <= s+2, the pure chain and the next)
                'b3_anc_mom': lambda: {c: (lambda x: Mom(x.mean, x.cov))(anc(c)) for c in old},
                'b3_anc_acfcov': lambda: {c: Mom(anc(c).mean, (chain[c].cov + anch[c].cov) / 2) for c in old},
                'b3_anc33': lambda: {c: anc(c, 1 / 3) for c in old},
                'b3_anc67': lambda: {c: anc(c, 2 / 3) for c in old},
                'b3_anc_near3': lambda: {c: anc(c, keep=lambda k, s: k >= t - 2) for c in old},
                'b3_anc_far3': lambda: {c: anc(c, keep=lambda k, s: k <= s + 2) for c in old}}
        if getattr(self, 'lite', False):  # --kadc_b_lite: only the two methods (sweeps)
            cfgs = {k: cfgs[k] for k in ('b3', 'b3_anc')}
        if getattr(self, 'base', False):
            cfgs.update(self._baselines(t, old, Xs, Fn, orig))
        if self.last:
            def acf(c):
                return (chain[c].mean + anch[c].mean) / 2, (chain[c].cov + anch[c].cov) / 2
            cfgs['dg_mu_orc'] = lambda: {c: Mom(self._oracle[c][0], acf(c)[1]) for c in old}
            cfgs['dg_cov_orc'] = lambda: {c: Mom(acf(c)[0], self._oracle[c][1]) for c in old}
        self.task_log[t]['n_paths'] = {str(s): t - s for s in range(t)}
        return cfgs

    def _sl1_fit(self, Xb, Xa):
        """SLDC beta_1 map (sldc_modules.update_statistics_with_linear_transform): ridge on normalised features,
        shrunk towards the identity by exp(-n / (alpha_t d))."""
        dev, comp = self.device, self.comp
        X, Y = F.normalize(Xb.to(dev), dim=1), F.normalize(Xa.to(dev), dim=1)
        d = X.size(1)
        W = torch.linalg.solve(X.T @ X + comp.gamma_1 * torch.eye(d, device=dev), X.T @ Y)
        w = math.exp(-X.size(0) / (comp.alpha_t * d))
        return (1 - w) * W + w * torch.eye(d, device=dev)

    def _lin(self, W, g, b=None):
        dev = self.device
        m = g.mean.to(dev) @ W + (0 if b is None else b)
        return Mom(m.cpu(), (W.T @ g.cov.to(dev) @ W + 1e-2 * torch.eye(W.size(0), device=dev)).cpu())

    @torch.no_grad()
    def _baselines(self, t, old, Xs, Fn, orig):
        """Update the baseline statistics from task t-1 to t (see the module docstring) and return their configs."""
        dev, comp, B = self.device, self.comp, self.bl
        xo, xn = Xs[t - 1].to(dev), Fn.to(dev)
        # SDC
        on, drift = F.normalize(xo, dim=1), xn - xo
        for c in old:
            g = B['sdc'].get(c, orig[c])
            w = torch.exp(-(on - F.normalize(g.mean.to(dev)[None], dim=1)).pow(2).sum(1) / (2 * 0.3 ** 2))
            B['sdc'][c] = Mom((g.mean.to(dev) + w @ drift / w.sum().clamp_min(1e-30)).cpu(), g.cov.cpu())
        # LDC
        X1 = torch.cat([xo, torch.ones(xo.size(0), 1, device=dev)], 1).double()
        A = torch.linalg.solve(X1.T @ X1 + 1e-6 * torch.eye(X1.size(1), device=dev, dtype=X1.dtype),
                               X1.T @ xn.double()).float()
        for c in old:
            B['ldc'][c] = self._lin(A[:-1], B['ldc'].get(c, orig[c]), A[-1])
        # B3 on the SLDC maps: step map t-1 -> t for the old paths, anchor map s -> t for the new path k = t
        srcs = sorted({self.intro[c] for c in old})
        W = {s: self._sl1_fit(Xs[s], Fn) for s in set(srcs) | {t - 1}}  # t - 1: the step map
        maps = {t - 1: comp.last_alpha2[0]}  # the beta_2 operator SLDC itself just used (step t-1 -> t)
        with torch.enable_grad():
            for s in srcs:
                if s != t - 1:
                    torch.manual_seed(self._seed2(t, 60 + s))  # optimize_nonlinear_transform uses the global RNG
                    maps[s], _ = comp.optimize_nonlinear_transform(Xs[s].to(dev), Fn.to(dev))
        gen = torch.Generator().manual_seed(self._seed2(t, 80))
        cpu = lambda g: Mom(g.mean.cpu(), g.cov.cpu())
        for c in old:
            s = self.intro[c]
            P1 = {k: self._lin(W[t - 1], g) for k, g in B['b3_sl1'].get(c, {}).items()} if s < t - 1 else {}
            P2 = {k: cpu(self.a2_apply(maps[t - 1], g, gen)) for k, g in B['b3_sl2'].get(c, {}).items()} \
                if s < t - 1 else {}
            P1[t], P2[t] = self._lin(W[s], orig[c]), cpu(self.a2_apply(maps[s], orig[c], gen))
            B['b3_sl1'][c], B['b3_sl2'][c] = P1, P2
        return {'sdc': lambda: {c: B['sdc'][c] for c in old}, 'ldc': lambda: {c: B['ldc'][c] for c in old},
                'b3_sl1': lambda: {c: Mix(list(B['b3_sl1'][c].values())) for c in old},
                'b3_sl2': lambda: {c: Mix(list(B['b3_sl2'][c].values())) for c in old}}

    def _samples(self, stats, gen):
        """As KADC._samples; a Mix gets the class's CA_SAMPLES draws split over its parts by its weights."""
        dev = self.device
        cached_Z = self.comp.cached_Z.to(dev)
        cached_Z = cached_Z[torch.randperm(cached_Z.size(0), device=dev, generator=gen)]
        samples, targets = [], []
        for c, g in stats.items():
            Z = _slice_cached(cached_Z, c, CA_SAMPLES)
            if isinstance(g, Mix):
                ch = torch.split(Z, g.split(Z.size(0)))
                samples.append(torch.cat([p.mean.to(dev) + z @ _chol(p, dev).t() for p, z in zip(g.parts, ch)]))
            else:
                samples.append(g.mean.to(dev) + torch.mm(Z, _chol(g, dev).t()))
            targets.append(torch.full((CA_SAMPLES,), c, device=dev))
        return torch.cat(samples), torch.cat(targets)
