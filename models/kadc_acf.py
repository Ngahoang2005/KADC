"""KADC ACF (post-hoc): Anchor-Chain Fusion, see my_run_out/kadc_acf/PROTOCOL.md.

Two estimates of an old class c (task s) under theta_t, both with C1 (ridge to identity + intercept, gamma by PRESS):
  chain   the chained step maps t-1 -> t applied to the chain memory, as KADCX1;
  anchor  the edge s -> t applied to the original statistics, as KADCX1.
acf: mu = (mu_ch + mu_an) / 2, Sigma = (Sigma_ch + Sigma_an) / 2 (= mix_0.5 of KADCX1). No LOCO, no learned weight.
Ablations: acf_mixcov adds (mu_an - mu_ch)(mu_an - mu_ch)^T / 4 to Sigma; acf_press uses the anchor weight
V_ch / (V_ch + V_an), V_ch = sum of the per-sample PRESS of the steps s+1..t, V_an = per-sample PRESS of the edge s -> t.
The error decomposition (sigma^2, rho, D, w*) against the oracle means is logged at the last task only.
"""
import logging
import time

import numpy as np
import torch

from models.kadc import Mom, PRESS_GRID
from models.kadc_x1 import KADCX1, CA_EXTRA
from models.lbr import ZGauss


class KADCACF(KADCX1):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.gfix = (k.get('args') or a[0]).get('rf_gamma')  # --rf_gamma: fixed gamma instead of PRESS
        self.press_step = {}  # k -> per-sample PRESS of the step k-1 -> k at its gamma

    def _extra_cfgs(self, t, old, Xs, Fn, ops, gs, chain, orig):
        """Hook for subclasses: more configurations {name: () -> {class: Mom}} built from the fitted maps."""
        return {}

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
            self.mem['c_r2i_press'] = dict(new)
            return

        tic = time.time()
        old = list(range(known))
        ops, gs, pr = {}, {}, {}
        for s in range(t):
            of, press = self.r2i_fit(Xs[s], Fn)
            gs[s], vals = self._argmin(press, PRESS_GRID)
            pr[s] = min(v for v in vals if np.isfinite(v)) / n
            gfix = getattr(self, 'gfix', None)
            if gfix == 0:  # unregularised least squares (gamma sweep end point)
                gs[s], pr[s] = 0.0, press(0.0) / n
            elif gfix is not None:  # fixed gamma for every map instead of PRESS (grid point, so PRESS is still exact)
                i = int(np.argmin(np.abs(np.log(PRESS_GRID) - np.log(gfix))))
                gs[s], pr[s] = float(PRESS_GRID[i]), vals[i] / n
            ops[s] = of(gs[s])
        self.press_step[t] = pr[t - 1]
        if not hasattr(self, 'press_edge'):
            self.press_edge = {}
        self.press_edge[t] = dict(pr)  # t -> {s: per-sample PRESS of the edge s -> t}
        chain = {c: self.r2i_apply(ops[t - 1], self.mem['c_r2i_press'][c]) for c in old}
        anchored = {c: self.r2i_apply(ops[self.intro[c]], orig[c]) for c in old}
        V_ch = {s: sum(self.press_step[k] for k in range(s + 1, t + 1)) for s in range(t)}
        w_press = {s: V_ch[s] / (V_ch[s] + pr[s]) if s < t - 1 else 0.5 for s in range(t)}  # s = t-1: same map
        log['time_s']['fit'] = time.time() - tic

        def mix(c, w, mixcov=False):
            a, h = anchored[c], chain[c]
            m = w * a.mean + (1 - w) * h.mean
            cov = w * a.cov + (1 - w) * h.cov
            if mixcov:
                dl = (a.mean - h.mean)[:, None]
                cov = cov + 0.25 * dl @ dl.T
            return Mom(m, cov)

        cfgs = {'acf': lambda: {c: mix(c, 0.5) for c in old},
                'acf_mixcov': lambda: {c: mix(c, 0.5, True) for c in old},
                'acf_press': lambda: {c: mix(c, w_press[self.intro[c]]) for c in old},
                'c_r2i_press': lambda: chain, 'a_press': lambda: anchored,
                **self._extra_cfgs(t, old, Xs, Fn, ops, gs, chain, orig)}
        if self.last:
            tic = time.time()
            oracle = self._oracle_stats(learner, data_manager)
            self._oracle = oracle  # for configurations of subclasses that use it (built lazily)
            dec = {}
            for s in range(t - 1):
                cls = [c for c in old if self.intro[c] == s]
                ms = torch.stack([oracle[c][0] for c in cls])
                ec = torch.stack([chain[c].mean for c in cls]).to(dev) - ms
                ea = torch.stack([anchored[c].mean for c in cls]).to(dev) - ms
                s_c, s_a = ec.pow(2).sum(1).mean().item(), ea.pow(2).sum(1).mean().item()
                cr = (ec * ea).sum(1).mean().item()
                D = s_c + s_a - 2 * cr
                w_star = (s_c - cr) / D if D > 0 else 0.5
                mse = lambda w: (ec + w * (ea - ec)).pow(2).sum(1).mean().item()
                dec[s] = {'age': t - s, 'mse_ch': s_c, 'mse_an': s_a, 'rho': cr / (s_c * s_a) ** 0.5, 'D': D,
                          'w_star': w_star, 'mse_0.5': mse(0.5), 'mse_press': mse(w_press[s]),
                          'mse_wstar': mse(min(max(w_star, 0.0), 1.0))}
            log['decomp'] = dec
            log['err'] = {v: torch.stack([make()[c].mean.to(dev) - oracle[c][0] for c in old]).norm(dim=1).mean().item()
                          for v, make in cfgs.items()}  # mean ||mu - mu*|| over the old classes
            log['err_age'] = {v: {t - s: torch.stack([make()[c].mean.to(dev) - oracle[c][0] for c in old
                                                      if self.intro[c] == s]).norm(dim=1).mean().item()
                                  for s in range(t)} for v, make in cfgs.items()}  # same, by age t - s
            for v, st in (('A', comp.linear_stats), ('c_a2', comp.weak_nonlinear_stats)):  # SLDC beta_1 / beta_2
                if not all(c in st for c in old):
                    continue
                e = {c: (st[c].mean.to(dev) - oracle[c][0]).norm().item() for c in old}
                log['err'][v] = sum(e.values()) / len(e)
                log['err_age'][v] = {t - s: sum(x for c, x in e.items() if self.intro[c] == s) /
                                            sum(self.intro[c] == s for c in old) for s in range(t)}
            log['time_s']['oracle'] = time.time() - tic

        tic = time.time()
        seeds = [('', self._seed(t, 3))] + ([(f'@{k}', self._seed2(t, k)) for k in CA_EXTRA] if self.last else [])
        for v, make in cfgs.items():
            st = {**{c: x for c, x in sorted(make().items())}, **new}
            for tag, sd in seeds:
                self.fcs[v + tag] = self._ca(learner._network.fc, st, sd)
            del st
        if self.last:
            lin, wn = comp.linear_stats, comp.weak_nonlinear_stats
            for k, st in (('A', {c: lin[c] for c in lin}), ('c_a2', {c: wn[c] for c in wn})):
                for tag, sd in seeds:
                    self.fcs[k + tag] = self._ca(learner._network.fc, st, sd)
            ora = {c: ZGauss(m, cv, 1.0) for c, (m, cv) in oracle.items()}
            self.fcs['F'] = self._ca(learner._network.fc, {**ora, **new}, self._seed(t, 3))
        log['time_s']['ca'] = time.time() - tic

        self.ops[t] = ops[t - 1]
        self.mem['c_r2i_press'] = {**chain, **new}
        log['gamma'] = gs
        log['press'] = {'edge': pr, 'step': dict(self.press_step)}  # edge s -> t: held-out MSE vs age t - s
        log['w_press'] = w_press
        logging.info(f'[KADC-ACF] task {t}: w_press={[round(v, 3) for v in w_press.values()]} '
                     f'press_edge={[round(v, 4) for v in pr.values()]} '
                     f'time={ {k: round(x, 1) for k, x in log["time_s"].items()} }')
