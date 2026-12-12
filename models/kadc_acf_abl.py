"""KADC ACF ablations (post-hoc): ACF (w = 0.5 for mu and Sigma) with one piece changed at a time.

Components (each its own chain memory and anchor maps, gamma by PRESS):
  acf_noint    no intercept: ridge to identity on u without centering, b = 0;
  acf_ridge0   ridge towards 0 instead of identity: Y = X W + b, W shrunk to 0;
  acf_cov_ch / acf_cov_an   mu fused, Sigma from one path only;
  c_r2i_press / a_press     one path only (chain, anchor); acf_mixcov as in KADCACF.
Replacements:
  gamma  acf_g{1e-4, 0.01, 1} fixed for every map; acf_g_orc picks gamma on the grid by the error of the mapped
         means against the oracle means (step map: all old classes of the chain memory; edge s -> t: classes of s);
  w      acf_w0.25, acf_w0.75, acf_press (as KADCACF), acf_wstar = per-source oracle w* clipped to [0, 1].
The oracle statistics are computed at every task (they only pick gamma_orc and w*; every other variant ignores them).
"""
import logging
import math
import time

import numpy as np
import torch

from models.kadc import Mom, PRESS_GRID
from models.kadc_acf import KADCACF
from models.kadc_x1 import CA_EXTRA
from models.lbr import ZGauss

FITS = {'press': (True, True), 'noint': (False, True), 'ridge0': (True, False)}  # (intercept, towards identity)
FIXED = (1e-4, 1e-2, 1.0)
VARS = ['press', 'noint', 'ridge0'] + [f'g{g:g}' for g in FIXED] + ['g_orc']


class KADCACFAbl(KADCACF):
    def fit(self, Xr, Yr, intercept=True, to_identity=True):
        """r2i_fit with the intercept and the shrinkage target as switches; 'B' is always the map minus I,
        so r2i_map / r2i_apply serve every variant."""
        dev = self.device
        d = Xr.size(1)
        X, Y = Xr.to(dev) / math.sqrt(d), Yr.to(dev) / math.sqrt(d)
        R = Y - X if to_identity else Y
        n = X.size(0)
        mx, mr = (X.mean(0), R.mean(0)) if intercept else (torch.zeros_like(X[0]), torch.zeros_like(R[0]))
        Xc, Rc = X - mx, R - mr
        U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        keep = S > S[0] * 1e-6
        U, S, Vh = U[:, keep], S[keep], Vh[keep]
        UtR = U.T @ Rc
        I = torch.eye(d, device=dev)

        def op(g):
            B = Vh.T @ ((S / (S.pow(2) + g))[:, None] * UtR)
            return {'B': B if to_identity else B - I, 'b': (mr - mx @ B) * math.sqrt(d), 'gamma': g}

        def press(g):
            f = S.pow(2) / (S.pow(2) + g)
            h = (1.0 / n if intercept else 0.0) + U.pow(2) @ f
            e = Rc - U @ (f[:, None] * UtR)
            return (e / (1 - h)[:, None]).pow(2).sum().item()
        return op, press

    def _process(self, learner, data_manager):
        t, comp, dev = learner._cur_task, self.comp, self.device
        known, total = learner._known_classes, learner._total_classes
        b = self._buf
        self._buf = None
        self.fcs = {}
        idx = torch.cat(b['idx'])
        Fo, Fn, Y = [torch.cat(b[k])[idx] for k in ('fb', 'fa', 'y')]
        Xs = {k: torch.cat(b[k])[idx] for k in self.keys}
        Xs[t - 1] = Fo
        n = Y.numel()
        log = {'task': t, 'n_train': int(n), 'time_s': {}}
        self.task_log[t] = log
        orig = comp.original_stats
        new_cls = list(range(known, total))
        new = {c: orig[c] for c in new_cls}
        for c in new_cls:
            self.intro[c] = t
        self.last = t == data_manager.nb_tasks - 1
        if t == 0:
            for v in VARS:
                self.mem[v] = dict(new)
            return

        tic = time.time()
        old = list(range(known))
        oracle = self._oracle_stats(learner, data_manager)
        log['time_s']['oracle'] = time.time() - tic
        tic = time.time()
        mu_o = {c: oracle[c][0] for c in old}
        fits = {k: {s: self.fit(Xs[s], Fn, *f) for s in range(t)} for k, f in FITS.items()}
        step, edge, gl = {}, {}, {}  # variant -> step op t-1 -> t, {s: op s -> t}, {s: gamma}
        pr = {}
        for k in FITS:
            gl[k] = {}
            for s, (of, press) in fits[k].items():
                gl[k][s], vals = self._argmin(press, PRESS_GRID)
                if k == 'press':
                    pr[s] = min(v for v in vals if np.isfinite(v)) / n
            edge[k] = {s: fits[k][s][0](gl[k][s]) for s in range(t)}
            step[k] = edge[k][t - 1]
        for g in FIXED:
            k = f'g{g:g}'
            edge[k] = {s: fits['press'][s][0](g) for s in range(t)}
            step[k] = edge[k][t - 1]

        def sq(op, ms, mt):  # summed squared error of mapped means
            return (self.r2i_map(op, torch.stack(ms).to(dev)) - torch.stack(mt)).pow(2).sum().item()
        of_step = fits['press'][t - 1][0]
        g_step, _ = self._argmin(lambda g: sq(of_step(g), [self.mem['g_orc'][c].mean for c in old],
                                              [mu_o[c] for c in old]), PRESS_GRID)
        step['g_orc'], edge['g_orc'], gl['g_orc'] = of_step(g_step), {}, {'step': g_step}
        for s in range(t):
            cls = [c for c in old if self.intro[c] == s]
            of = fits['press'][s][0]
            gl['g_orc'][s], _ = self._argmin(lambda g: sq(of(g), [orig[c].mean for c in cls], [mu_o[c] for c in cls]),
                                             PRESS_GRID)
            edge['g_orc'][s] = of(gl['g_orc'][s])

        chain = {v: {c: self.r2i_apply(step[v], self.mem[v][c]) for c in old} for v in VARS}
        anch = {v: {c: self.r2i_apply(edge[v][self.intro[c]], orig[c]) for c in old} for v in VARS}

        self.press_step[t] = pr[t - 1]
        V_ch = {s: sum(self.press_step[k] for k in range(s + 1, t + 1)) for s in range(t)}
        w_press = {s: V_ch[s] / (V_ch[s] + pr[s]) if s < t - 1 else 0.5 for s in range(t)}
        w_star = {}
        for s in range(t):  # oracle w* of the PRESS paths, as the decomposition of KADCACF
            cls = [c for c in old if self.intro[c] == s]
            ms = torch.stack([mu_o[c] for c in cls])
            ec = torch.stack([chain['press'][c].mean for c in cls]) - ms
            ea = torch.stack([anch['press'][c].mean for c in cls]) - ms
            D = (ea - ec).pow(2).sum().item()
            w_star[s] = min(max(-(ec * (ea - ec)).sum().item() / D, 0.0), 1.0) if D > 1e-12 else 0.5
        log['time_s']['fit'] = time.time() - tic

        def mix(c, v, w, cov):
            a, h = anch[v][c], chain[v][c]
            if cov == 'ch':
                return Mom(w * a.mean + (1 - w) * h.mean, h.cov)
            if cov == 'an':
                return Mom(w * a.mean + (1 - w) * h.mean, a.cov)
            m, cv = w * a.mean + (1 - w) * h.mean, w * a.cov + (1 - w) * h.cov
            if cov == 'mixcov':
                dl = (a.mean - h.mean)[:, None]
                cv = cv + 0.25 * dl @ dl.T
            return Mom(m, cv)

        def fused(v='press', w=lambda s: 0.5, cov='mix'):
            return {c: mix(c, v, w(self.intro[c]), cov) for c in old}
        cfgs = {'acf': lambda: fused(), 'c_r2i_press': lambda: chain['press'], 'a_press': lambda: anch['press'],
                'acf_mixcov': lambda: fused(cov='mixcov'), 'acf_cov_ch': lambda: fused(cov='ch'),
                'acf_cov_an': lambda: fused(cov='an'), 'acf_press': lambda: fused(w=lambda s: w_press[s]),
                'acf_wstar': lambda: fused(w=lambda s: w_star[s]),
                'acf_w0.25': lambda: fused(w=lambda s: 0.25), 'acf_w0.75': lambda: fused(w=lambda s: 0.75)}
        for v in VARS[1:]:
            cfgs[f'acf_{v}'] = (lambda v=v: fused(v=v))

        tic = time.time()
        seeds = [('', self._seed(t, 3))] + ([(f'@{k}', self._seed2(t, k)) for k in CA_EXTRA] if self.last else [])
        for k, make in cfgs.items():
            st = {**{c: x for c, x in sorted(make().items())}, **new}
            for tag, sd in seeds:
                self.fcs[k + tag] = self._ca(learner._network.fc, st, sd)
            del st
        if self.last:
            lin, wn = comp.linear_stats, comp.weak_nonlinear_stats
            for k, st in (('A', {c: lin[c] for c in lin}), ('c_a2', {c: wn[c] for c in wn})):
                for tag, sd in seeds:
                    self.fcs[k + tag] = self._ca(learner._network.fc, st, sd)
            ora = {c: ZGauss(m, cv, 1.0) for c, (m, cv) in oracle.items()}
            self.fcs['F'] = self._ca(learner._network.fc, {**ora, **new}, self._seed(t, 3))
        log['time_s']['ca'] = time.time() - tic

        # mean error against the oracle means, per variant (fused at w = 0.5 unless the variant changes w)
        log['err'] = {k: float(np.mean([(m.mean.to(dev) - mu_o[c]).pow(2).sum().item() for c, m in make().items()]))
                      for k, make in cfgs.items()}
        self.ops[t] = step['press']
        for v in VARS:
            self.mem[v] = {**chain[v], **new}
        log['gamma'] = gl
        log['w_press'], log['w_star'] = w_press, w_star
        logging.info(f'[KADC-ACF-ABL] task {t}: gamma_orc={gl["g_orc"]} w_star={[round(x, 2) for x in w_star.values()]} '
                     f'time={ {k: round(x, 1) for k, x in log["time_s"].items()} }')
