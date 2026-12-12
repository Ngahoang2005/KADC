"""KADC keyframe transport (post-hoc), see my_run_out/kadc_kf/PROTOCOL.md.

The snapshots theta_0..theta_t are the nodes; edge k -> t is the ridge-to-identity map (C1 + PRESS) fitted at task t
on D_t, from f_{theta_k} to f_{theta_t}. A class of task s reaches t through a transit point k in {s, ..., t-1}: the
estimate kept at k, then the edge k -> t. k = s is the anchor, k = t-1 the chain, the others are keyframes.
The paths of a source task are mixed with w = argmin w^T C_lam w, sum w = 1 (w >= 0 for 'simplex'), where
C_pq = sum_c' <e_c'^p, e_c'^q> over the new classes c' of task t (leave one class out: only the last edge of a path is
refitted without c'; the earlier edges were fitted before c' existed) and C_lam = (1 - lam) C + lam diag(C).
'lev' variants scale C per class by sqrt(h_p(x_c) / mean h_p(x_c')), the leverage of the class mean on the last edge.
mem 'chain': the estimate kept at k is the pure chain (kf2 = loco_opt of KADCX1); mem 'fused': it is the variant's own
mixture at k (recursive keyframes). At the last task the oracle weights use the true old-class means.
"""
import itertools
import logging
import math
import time

import numpy as np
import torch
from scipy.stats import spearmanr

from models.kadc import Mom, PRESS_GRID
from models.kadc_x1 import KADCX1, CA_EXTRA
from models.lbr import ZGauss

VARIANTS = {
    'kf2': dict(mem='chain', paths='2', lam=0.0, cons='simplex', lev=False),  # = loco_opt of KADCX1
    'kf_l0': dict(mem='chain', paths='all', lam=0.0, cons='simplex', lev=False),
    'kf_l0.25': dict(mem='chain', paths='all', lam=0.25, cons='simplex', lev=False),
    'kf_l0.5': dict(mem='chain', paths='all', lam=0.5, cons='simplex', lev=False),
    'kf_l1': dict(mem='chain', paths='all', lam=1.0, cons='simplex', lev=False),
    'kf_l0_aff': dict(mem='chain', paths='all', lam=0.0, cons='affine', lev=False),
    'kf_l0.5_aff': dict(mem='chain', paths='all', lam=0.5, cons='affine', lev=False),
    'kf2_lev': dict(mem='chain', paths='2', lam=0.0, cons='simplex', lev=True),
    'kf_l0.5_lev': dict(mem='chain', paths='all', lam=0.5, cons='simplex', lev=True),
    'kf_l1_lev': dict(mem='chain', paths='all', lam=1.0, cons='simplex', lev=True),
    'rec2': dict(mem='fused', paths='2', lam=0.0, cons='simplex', lev=False),
    'rec_l0.5': dict(mem='fused', paths='all', lam=0.5, cons='simplex', lev=False),
}
ORACLES = {'kf2_orc': '2', 'kf_orc': 'all'}  # last task only


def _paths(spec, s, t):
    """Transit points of a class of task s at task t, ascending: the anchor first, the chain (reference) last."""
    return list(range(s, t)) if spec == 'all' else sorted({s, t - 1})


def _qp_diff(H, h, cons):
    """argmin w^T H w + 2 h^T w over the weights of the non-reference paths (the reference gets 1 - sum w).
    'simplex': w >= 0 and sum w <= 1, exact by enumerating the faces; 'affine': unconstrained."""
    m = len(h)
    if cons == 'affine':
        return np.linalg.lstsq(H, -h, rcond=None)[0]
    if m == 1:  # closed form (= KADCX1 loco_opt for lam = 0)
        return np.array([min(max(-h[0] / H[0, 0], 0.0), 1.0) if H[0, 0] > 0 else 0.5])
    best, wb = np.inf, None
    for r in range(1, m + 2):
        for S in itertools.combinations(range(m + 1), r):  # index m: the reference path
            F = [i for i in S if i < m]
            w = np.zeros(m)
            if m in S:
                if F:
                    wF = np.linalg.lstsq(H[np.ix_(F, F)], -h[F], rcond=None)[0]
                    if (wF <= 0).any() or wF.sum() >= 1:
                        continue
                    w[F] = wF
            else:  # reference weight 0: sum w_F = 1
                n = len(F)
                K = np.zeros((n + 1, n + 1))
                K[:n, :n], K[:n, n], K[n, :n] = H[np.ix_(F, F)], 1.0, 1.0
                sol = np.linalg.lstsq(K, np.concatenate([-h[F], [1.0]]), rcond=None)[0]
                if (sol[:n] <= 0).any():
                    continue
                w[F] = sol[:n]
            q = w @ H @ w + 2 * h @ w
            if q < best:
                best, wb = q, w
    return wb


def _qp_full(C):
    """argmin w^T C w over the simplex, exact by enumerating the supports."""
    K = len(C)
    if K == 1:
        return np.ones(1)
    best, wb = np.inf, None
    for r in range(1, K + 1):
        for S in itertools.combinations(range(K), r):
            S = list(S)
            CS = C[np.ix_(S, S)]
            u = np.linalg.lstsq(CS, np.ones(r), rcond=None)[0]
            if u.sum() <= 0:
                continue
            wS = u / u.sum()
            if (wS <= 0).any():
                continue
            q = wS @ CS @ wS
            if q < best:
                best, wb = q, np.zeros(K)
                wb[S] = wS
    return wb


class _Sums:
    """Sums over the held-out classes of the error vectors of K paths (reference = the last one): C_pq = sum <e_p, e_q>,
    and in difference coordinates b_p = sum <e_r, e_r - e_p>, G_pq = sum <e_r - e_p, e_r - e_q>.
    b and diag(G) are the num / den of KADCX1._loco_terms, summed the same way."""

    def __init__(self, K):
        self.K = K
        self.C = np.zeros((K, K))
        self.b = np.zeros(K - 1)
        self.G = np.zeros((K - 1, K - 1))

    def add(self, E):
        for p in range(self.K):
            self.C[p, p] += E[p].pow(2).sum().item()
            for q in range(p + 1, self.K):
                v = (E[p] * E[q]).sum().item()
                self.C[p, q] += v
                self.C[q, p] += v
        er = E[-1]
        dif = [er - e for e in E[:-1]]
        for p, dp in enumerate(dif):
            self.b[p] += (er * dp).sum().item()
            self.G[p, p] += dp.pow(2).sum().item()
            for q in range(p + 1, len(dif)):
                v = (dp * dif[q]).sum().item()
                self.G[p, q] += v
                self.G[q, p] += v

    def weights(self, lam, cons):
        """Per-source weights, in path order."""
        if self.K == 1:
            return [1.0]
        if lam == 0:
            H, h = self.G.copy(), -self.b
        else:
            D = np.diag(self.C)
            H = (1 - lam) * self.G + lam * (D[-1] * np.ones((self.K - 1, self.K - 1)) + np.diag(D[:-1]))
            h = -(1 - lam) * self.b - lam * D[-1] * np.ones(self.K - 1)
        wf = _qp_diff(H, h, cons)
        return [float(x) for x in wf] + [1.0 - float(wf.sum())]


def _wlev(Cl, ratios, lam):
    """Per-class weights: C_lam scaled by sqrt(h_p(x) / hbar_p) on both sides, minimised over the simplex
    (lam = 1: w_p proportional to 1 / (C_pp h_p(x) / hbar_p))."""
    sig = np.sqrt(ratios)
    Cc = Cl * np.outer(sig, sig)
    if lam == 1:
        u = 1.0 / np.diag(Cc)
        return [float(x) for x in u / u.sum()]
    return [float(x) for x in _qp_full(Cc)]


def _shrink(C, lam):
    return (1 - lam) * C + lam * np.diag(np.diag(C))


class KADCKF(KADCX1):
    variants, oracles = VARIANTS, ORACLES

    def __init__(self, args, compensator, convnet):
        super().__init__(args, compensator, convnet)
        V = self.variants
        self.keep_hist = any(o['mem'] == 'chain' and o['paths'] == 'all' for o in V.values()) or bool(self.oracles)
        self.chain_hist = {}  # k -> {class: Mom}: the chain memory after task k (only when a chain path needs k < t-1)
        self.rec = {v: {} for v, o in V.items() if o['mem'] == 'fused'}  # v -> k -> {class: Mom}
        self.rec_maps = {v: {} for v, o in V.items() if o['mem'] == 'fused' and not o['lev']}  # (s, k) -> (A, b)
        self.flev = [v for v, o in V.items() if o['mem'] == 'fused' and o['lev']]
        self.tinfo = {}  # task j -> edges i -> j, their gammas and leverage functions (for the 'fused' + 'lev' points)
        self.vinfo = {v: {} for v in self.flev}  # v -> task j -> {'C': {s: C_lam}, 'hbar': {(s, i): mean leverage}}

    @torch.no_grad()
    def _lev_fn(self, Xr):
        """x -> 1/n + x~^T (Xc^T Xc + g I)^{-1} x~ for the ridge fit of r2i_fit on Xr (u = f / sqrt(d), x~ centred): the
        posterior variance of the fitted map at x, up to sigma^2. Directions outside the row space of Xc get 1/g."""
        dev = self.device
        d = Xr.size(1)
        X = Xr.to(dev) / math.sqrt(d)
        n = X.size(0)
        mx = X.mean(0)
        _, S, Vh = torch.linalg.svd(X - mx, full_matrices=False)
        keep = S > S[0] * 1e-6
        S, Vh = S[keep], Vh[keep]

        def lev(g, x):
            xt = x.to(dev) / math.sqrt(d) - mx
            c2 = (xt @ Vh.T).pow(2)
            return 1.0 / n + (c2 / (S.pow(2) + g)).sum(1) + (xt.pow(2).sum(1) - c2.sum(1)).clamp(min=0) / g
        return lev

    @staticmethod
    def _mix_stats(terms):
        """sum_p w_p (mu_p, Sigma_p) in path order (two paths: w_a * anchor + w_r * chain, as KADCX1._mix). With
        negative (affine) weights the covariances use the positive part, renormalised."""
        if len(terms) == 1:
            return terms[0][1]
        wc = [w for w, _ in terms]
        if min(wc) < 0:
            pos = [max(w, 0.0) for w in wc]
            wc = [w / sum(pos) for w in pos]
        m = cv = None
        for (w, g), u in zip(terms, wc):
            m = w * g.mean if m is None else m + w * g.mean
            cv = u * g.cov if cv is None else cv + u * g.cov
        return Mom(m, cv)

    def _kept(self, mem, v, c, s, k, t):
        """The estimate of class c (task s) kept at transit point k."""
        if k == s:
            return self.comp.original_stats[c]
        if mem == 'chain':
            return self.mem['c_r2i_press'][c] if k == t - 1 else self.chain_hist[k][c]
        return self.rec[v][k][c]

    def _path(self, mem, v, c, s, k, t, ops_e, chain, anchored):
        """Statistics of class c (task s) transported through transit point k."""
        if k == s:
            return anchored[c]
        if mem == 'chain' and k == t - 1:
            return chain[c]
        return self.r2i_apply(ops_e[k], self._kept(mem, v, c, s, k, t))

    def _stats(self, mem, v, spec, old, t, ops_e, chain, anchored, w_of):
        out = {}
        for c in old:
            s = self.intro[c]
            ks = _paths(spec, s, t)
            terms = [(wk, self._path(mem, v, c, s, k, t, ops_e, chain, anchored))
                     for k, wk in zip(ks, w_of(c)) if wk != 0 or len(ks) <= 2]
            out[c] = self._mix_stats(terms)
        return out

    @torch.no_grad()
    def _compose(self, v, w_src, ops_e, t):
        """The fused transport s -> t of variant v as one affine map (the LOCO inputs of the later tasks)."""
        spec = self.variants[v]['paths']
        eye = torch.eye(ops_e[0]['B'].size(0), device=self.device)
        maps = {}
        for s in range(t):
            A = bb = None
            for k, wk in zip(_paths(spec, s, t), w_src[s]):
                M, bk = eye + ops_e[k]['B'], ops_e[k]['b']
                if k != s:
                    Ap, bp = self.rec_maps[v][(s, k)]
                    M, bk = Ap @ M, bp @ M + bk
                A = wk * M if A is None else A + wk * M
                bb = wk * bk if bb is None else bb + wk * bk
            maps[(s, t)] = (A, bb)
        self.rec_maps[v] = maps if spec == '2' else {**self.rec_maps[v], **maps}

    @torch.no_grad()
    def _fpoint(self, v, s, k, x, memo):
        """T_s^(k)(x) for a 'fused' + 'lev' variant: a point of task s carried to task k, each task mixing its paths with
        the weights of the point itself (leverage of its own path inputs). The class means follow the same rule."""
        if k == s:
            return x
        if k not in memo:
            o = self.variants[v]
            ti, vi = self.tinfo[k], self.vinfo[v][k]
            ks = _paths(o['paths'], s, k)
            ys = [self._fpoint(v, s, i, x, memo) for i in ks]
            w = _wlev(vi['C'][s], [ti['lev'][i](ti['g'][i], y).item() / vi['hbar'][(s, i)] for i, y in zip(ks, ys)],
                      o['lam'])
            out = None
            for i, y, wi in zip(ks, ys, w):
                z = wi * self.r2i_map(ti['ops'][i], y)
                out = z if out is None else out + z
            memo[k] = out
        return memo[k]

    def _process(self, learner, data_manager):
        t, comp, dev = learner._cur_task, self.comp, self.device
        V = self.variants
        known, total = learner._known_classes, learner._total_classes
        b = self._buf
        self._buf = None
        self.fcs = {}
        idx = torch.cat(b['idx'])
        Fo, Fn, Y = [torch.cat(b[k])[idx] for k in ('fb', 'fa', 'y')]  # the order of extract_features_before_after
        Xs = {k: torch.cat(b[k])[idx] for k in self.keys}
        Xs[t - 1] = Fo
        log = {'task': t, 'n_train': int(Y.numel()), 'time_s': {}}
        self.task_log[t] = log
        orig = comp.original_stats
        new_cls = list(range(known, total))
        new = {c: orig[c] for c in new_cls}
        for c in new_cls:
            self.intro[c] = t
        self.last = t == data_manager.nb_tasks - 1
        if t == 0:
            self.mem['c_r2i_press'] = dict(new)
            if self.keep_hist:
                self.chain_hist[0] = self.mem['c_r2i_press']
            for v in self.rec:
                self.rec[v][0] = dict(new)
            return

        tic = time.time()
        old = list(range(known))
        ops_e, g_e = {}, {}  # edges k -> t; k = t-1 is the chain edge (Xs[t-1] = Fo)
        for k in range(t):
            of, pr = self.r2i_fit(Xs[k], Fn)
            g_e[k], _ = self._argmin(pr, PRESS_GRID)
            ops_e[k] = of(g_e[k])
        chain = {c: self.r2i_apply(ops_e[t - 1], self.mem['c_r2i_press'][c]) for c in old}
        anchored = {c: self.r2i_apply(ops_e[self.intro[c]], orig[c]) for c in old}
        lev_on = any(o['lev'] for o in V.values())
        L_f = {k: self._lev_fn(Xs[k]) for k in range(t)} if lev_on else None
        log['gamma'] = g_e
        log['time_s']['fit'] = time.time() - tic

        # leave-one-class-out errors of every path; only the last edge is refitted without the held-out class
        tic = time.time()
        specs = sorted({o['paths'] for o in V.values() if o['mem'] == 'chain'} | {'2'} | set(self.oracles.values()))
        sums = {(spec, s): _Sums(len(_paths(spec, s, t))) for spec in specs for s in range(t)}
        rsums = {(v, s): _Sums(len(_paths(V[v]['paths'], s, t))) for v in self.rec for s in range(t)}
        hbar = {(s, k): 0.0 for s in range(t) for k in range(s, t)}  # chain inputs
        fhbar = {v: {(s, k): 0.0 for s in range(t) for k in range(s, t)} for v in self.flev}
        for c in new_cls:
            ho, tr = Y == c, Y != c
            yc = Fn[ho].mean(0).to(dev)
            E_l = {k: self.r2i_fit(Xs[k][tr], Fn[tr])[0](g_e[k]) for k in range(t)}
            L_l = {k: self._lev_fn(Xs[k][tr]) for k in range(t)} if lev_on else None
            for s in range(t):
                xc = Xs[s][ho].mean(0).to(dev)[None]
                err, xr = {}, xc
                for k in range(s, t):
                    if k > s:
                        xr = self.r2i_map(self.ops[k], xr)
                    err[k] = self.r2i_map(E_l[k], xr)[0] - yc
                    if lev_on:
                        hbar[(s, k)] += L_l[k](g_e[k], xr).item() / len(new_cls)
                for spec in specs:
                    sums[(spec, s)].add([err[k] for k in _paths(spec, s, t)])
                for v in self.rec:
                    memo, ev = {}, []
                    for k in _paths(V[v]['paths'], s, t):
                        if k == s:
                            ev.append(err[s])
                            if v in fhbar:
                                fhbar[v][(s, k)] += L_l[k](g_e[k], xc).item() / len(new_cls)
                        elif v in fhbar:
                            y = self._fpoint(v, s, k, xc, memo)
                            ev.append(self.r2i_map(E_l[k], y)[0] - yc)
                            fhbar[v][(s, k)] += L_l[k](g_e[k], y).item() / len(new_cls)
                        else:
                            A, bb = self.rec_maps[v][(s, k)]
                            ev.append(self.r2i_map(E_l[k], xc @ A + bb)[0] - yc)
                    rsums[(v, s)].add(ev)
        log['time_s']['loco'] = time.time() - tic

        tic = time.time()
        W = {v: {s: (rsums[(v, s)] if o['mem'] == 'fused' else sums[(o['paths'], s)]).weights(o['lam'], o['cons'])
                 for s in range(t)} for v, o in V.items() if not o['lev']}
        Wc, hc = {}, {}
        for v, o in V.items():
            if not o['lev']:
                continue
            mem, hb = o['mem'], (fhbar[v] if o['mem'] == 'fused' else hbar)
            h_of = {}
            for k in range(t):  # leverage of the kept class means on edge k -> t (k = intro: the original mean)
                if mem == 'chain' and self.keep_hist:  # every class of task <= k, the batch of the first screen
                    cls = [c for c in old if self.intro[c] <= k]
                else:
                    cls = [c for c in old if self.intro[c] <= k and k in _paths(o['paths'], self.intro[c], t)]
                if cls:
                    x = torch.stack([self._kept(mem, v, c, self.intro[c], k, t).mean.to(dev) for c in cls])
                    h_of.update({(c, k): h for c, h in zip(cls, L_f[k](g_e[k], x).tolist())})
            Wc[v] = {}
            for c in old:
                s = self.intro[c]
                ks = _paths(o['paths'], s, t)
                S = rsums[(v, s)] if mem == 'fused' else sums[(o['paths'], s)]
                Wc[v][c] = _wlev(_shrink(S.C, o['lam']), [h_of[(c, k)] / hb[(s, k)] for k in ks], o['lam'])
            if mem == 'chain':
                hc.update(h_of)
        log['time_s']['weights'] = time.time() - tic

        if self.last:
            tic = time.time()
            oracle = self._oracle_stats(learner, data_manager)
            W_orc, diag = {v: {} for v in self.oracles}, {}
            for s in range(t) if self.oracles else ():
                cls = [c for c in old if self.intro[c] == s]
                ks = _paths('all', s, t)
                mu_star = torch.stack([oracle[c][0] for c in cls])
                Ep = []
                for k in ks:
                    if k == s:
                        m = torch.stack([anchored[c].mean for c in cls]).to(dev)
                    elif k == t - 1:
                        m = torch.stack([chain[c].mean for c in cls]).to(dev)
                    else:
                        m = self.r2i_map(ops_e[k], torch.stack([self.chain_hist[k][c].mean.to(dev) for c in cls]))
                    Ep.append(m - mu_star)
                Ct = np.array([[(Ep[p] * Ep[q]).sum().item() for q in range(len(ks))] for p in range(len(ks))])
                for v, spec in self.oracles.items():
                    ii = [ks.index(k) for k in _paths(spec, s, t)]
                    W_orc[v][s] = [float(x) for x in _qp_full(Ct[np.ix_(ii, ii)])]
                diag[s] = {'keys': ks, 'C_true': (Ct / len(cls)).tolist(),
                           'C_loco': (sums[('all', s)].C / len(new_cls)).tolist()}
                if hc and all((c, k) in hc for c in cls for k in ks):
                    diag[s]['lev_err_rho'] = [float(spearmanr([hc[(c, k)] for c in cls],
                                                              Ep[i].pow(2).sum(1).tolist()).correlation)
                                              for i, k in enumerate(ks)]
            log['oracle'], log['w_orc'] = diag, W_orc
            log['time_s']['oracle'] = time.time() - tic

        tic = time.time()
        seeds = [('', self._seed(t, 3))] + ([(f'@{k}', self._seed2(t, k)) for k in CA_EXTRA] if self.last else [])

        def ca(name, st, tags):
            st = {**{c: x for c, x in sorted(st.items())}, **new}
            for tag, sd in tags:
                self.fcs[name + tag] = self._ca(learner._network.fc, st, sd)

        for v, o in V.items():
            w_of = (lambda c, v=v: Wc[v][c]) if o['lev'] else (lambda c, v=v: W[v][self.intro[c]])
            st = self._stats(o['mem'], v, o['paths'], old, t, ops_e, chain, anchored, w_of)
            ca(v, st, seeds)
            if o['mem'] == 'fused':
                if o['lev']:
                    self.vinfo[v][t] = {'C': {s: _shrink(rsums[(v, s)].C, o['lam']) for s in range(t)},
                                        'hbar': dict(fhbar[v])}
                else:
                    self._compose(v, W[v], ops_e, t)
                self.rec[v][t] = {**st, **new}
                if o['paths'] == '2':
                    self.rec[v] = {t: self.rec[v][t]}
            del st
        if self.flev:
            self.tinfo[t] = {'ops': ops_e, 'g': g_e, 'lev': L_f}
        if self.last:
            for v, spec in self.oracles.items():
                ca(v, self._stats('chain', v, spec, old, t, ops_e, chain, anchored,
                                  lambda c, v=v: W_orc[v][self.intro[c]]), seeds)
            lin, wn = comp.linear_stats, comp.weak_nonlinear_stats
            for k, st in (('A', {c: lin[c] for c in lin}), ('c_a2', {c: wn[c] for c in wn})):
                for tag, sd in seeds:
                    self.fcs[k + tag] = self._ca(learner._network.fc, st, sd)
            ora = {c: ZGauss(m, cv, 1.0) for c, (m, cv) in oracle.items()}
            self.fcs['F'] = self._ca(learner._network.fc, {**ora, **new}, self._seed(t, 3))
            ca('c_r2i_press', chain, seeds[:1])
            ca('a_press', anchored, seeds[:1])
        log['time_s']['ca'] = time.time() - tic

        self.ops[t] = ops_e[t - 1]
        self.mem['c_r2i_press'] = {**chain, **new}
        if self.keep_hist:
            self.chain_hist[t] = self.mem['c_r2i_press']
        log['w'] = W
        log['w_lev'] = Wc
        log['loco'] = {'num': {s: float(sums[('2', s)].b[0]) for s in range(t) if sums[('2', s)].K == 2},
                       'den': {s: float(sums[('2', s)].G[0, 0]) for s in range(t) if sums[('2', s)].K == 2}}
        log['C_loco'] = {s: (sums[(specs[-1], s)].C / len(new_cls)).tolist() for s in range(t)}
        log['hbar'] = {f'{s},{k}': h for (s, k), h in hbar.items()} if lev_on else {}
        logging.info(f'[KADC-KF] task {t}: time={ {k: round(x, 1) for k, x in log["time_s"].items()} }')


VARIANTS2 = {k: VARIANTS[k] for k in ('kf2', 'kf2_lev', 'rec2', 'rec_l0.5')}
VARIANTS2.update({'rec2_lev': dict(mem='fused', paths='2', lam=0.0, cons='simplex', lev=True),
                  'rec_l0.5_lev': dict(mem='fused', paths='all', lam=0.5, cons='simplex', lev=True)})


class KADCKF2(KADCKF):
    """Stage 2: the candidates kept after the CUB / seed-1993 screen, plus fused memory with per-class weights."""
    variants, oracles = VARIANTS2, {}
