"""KADC RF ablations (post-hoc): the recursive filter of models/kadc_rf.py with one piece changed at a time.

Every variant is a filter: short = step map on its state (or on the pure chain if not recursive), long = edge s -> t on
the original statistics, g = lam * 1/2 + (1 - lam) * g_prec (g_prec from the closed-form variances), s = t-1: g = 0.
  gain      rf (lam 1), rf_l0.75, rf_prec (lam 0.5), rf_l0.25, rf_ivw (lam 0), rf_orc (oracle g*, recursive, ceiling)
  recursion acf, acf_prec, acf_ivw: same gains, short prediction from the pure chain (not recursive)
  variance  rf_ivw_nok (k = 0), rf_ivw_noprop (V_sh = v_sh, the state variance is not carried),
            rf_ivw_boot (bootstrap B = 20 by image instead of the closed form)
  Sigma     rf_ivw_covsh / rf_ivw_covlg: mean fused, Sigma from the short / long prediction only
  estimator rf_noint (no intercept), rf_ridge0 (ridge towards 0); gamma without PRESS: rf_g{1e-4 .. 100} (one fixed
            gamma for every map, the grid E1_GAMMAS) and rf_g_orc (gamma of each map on PRESS_GRID by the error of
            the mapped means against the oracle means: step map on the variant's own states, edge s -> t on the
            original means of the classes of s); all with g = 1/2
References: c_r2i_press (pure chain), a_press (anchor); at the last task A, c_a2 (SLDC) and F (oracle).
rf, rf_prec, rf_ivw and acf are the configurations of KADCRF (same maps, states and CA seeds: gate 0).
States are kept on the CPU (Mom), one per recursive variant plus the pure chain; a variant's state is replaced right
after its update (200 classes x 22 states of 768 x 768 covariances are about 10 GB).
"""
import logging
import time

import numpy as np
import torch

from models.kadc import E1_GAMMAS, Mom, PRESS_GRID
from models.kadc_acf_abl import KADCACFAbl
from models.kadc_racf import _tcov
from models.kadc_rf import KADCRF
from models.kadc_x1 import CA_EXTRA
from models.lbr import ZGauss

FITS = {'press': None, 'noint': (False, True), 'ridge0': (True, False)}  # (intercept, towards identity)
FIXED = {f'g{g:g}': g for g in E1_GAMMAS}  # PRESS fit, gamma fixed
DEF = dict(fit='press', rec=True, lam=1.0, var='cf', k=True, prop=True, cov='mix')
VARIANTS = {k: {**DEF, **v} for k, v in {
    'rf': {}, 'rf_l0.75': dict(lam=0.75), 'rf_prec': dict(lam=0.5), 'rf_l0.25': dict(lam=0.25),
    'rf_ivw': dict(lam=0.0), 'rf_orc': dict(lam='orc'),
    'acf': dict(rec=False), 'acf_prec': dict(rec=False, lam=0.5), 'acf_ivw': dict(rec=False, lam=0.0),
    'rf_ivw_nok': dict(lam=0.0, k=False), 'rf_ivw_noprop': dict(lam=0.0, prop=False),
    'rf_ivw_boot': dict(lam=0.0, var='boot'),
    'rf_ivw_covsh': dict(lam=0.0, cov='sh'), 'rf_ivw_covlg': dict(lam=0.0, cov='lg'),
    'rf_noint': dict(fit='noint'), 'rf_ridge0': dict(fit='ridge0'),
    **{f'rf_{k}': dict(fit=k) for k in FIXED}, 'rf_g_orc': dict(fit='g_orc'),
}.items()}
REC = [v for v, c in VARIANTS.items() if c['rec']]
NBOOT = 20


class KADCRFAbl(KADCRF):
    fit = KADCACFAbl.fit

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
            for v in REC + ['chain']:
                self.st[v] = {c: (orig[c], 0.0) for c in new_cls}
            return

        old = list(range(known))
        src = torch.tensor([self.intro[c] for c in old], device=dev)
        same = src == t - 1
        diff = ~same
        tic = time.time()
        oracle = self._oracle_stats(learner, data_manager)
        mu_star = torch.stack([oracle[c][0] for c in old]).to(dev)
        log['time_s']['oracle'] = time.time() - tic

        # maps of every estimator: {fit: {s: op}}, gamma by PRESS (or fixed)
        tic = time.time()
        ops, gs = {f: {} for f in list(FITS) + list(FIXED) + ['g_orc']}, {f: {} for f in list(FITS) + list(FIXED) + ['g_orc']}
        of_press = {}
        for s in range(t):
            for f, sw in FITS.items():
                of, press = self.r2i_fit(Xs[s], Fn) if sw is None else self.fit(Xs[s], Fn, *sw)
                gs[f][s], _ = self._argmin(press, PRESS_GRID)
                ops[f][s] = of(gs[f][s])
                if f == 'press':
                    of_press[s] = of
                    for k, g in FIXED.items():
                        gs[k][s], ops[k][s] = g, of(g)
        sq = lambda op, x, y: (self.r2i_map(op, x) - y).pow(2).sum().item()
        for s in range(t):  # oracle gamma of the edge s -> t: original means of the classes of s
            m = src == s
            x0 = torch.stack([orig[c].mean for c in old]).to(dev)[m]
            gs['g_orc'][s], _ = self._argmin(lambda g: sq(of_press[s](g), x0, mu_star[m]), PRESS_GRID)
            ops['g_orc'][s] = of_press[s](gs['g_orc'][s])
        dd = ops['press'][t - 1]['B'].size(0)
        a = (torch.eye(dd, device=dev) + ops['press'][t - 1]['B']).pow(2).sum().item() / dd
        long_ = lambda f: {c: self.r2i_apply(ops[f][self.intro[c]], orig[c]) for c in old}
        lg_press = long_('press')  # other estimators: built when their variant runs, then dropped (memory)
        log['time_s']['fit'] = time.time() - tic

        # closed-form pieces (PRESS fits) and the bootstrap of the long predictions (rf_ivw_boot)
        tic = time.time()
        CF = {s: self._cf_fit(Xs[s], Fn, gs['press'][s]) for s in range(t)}
        mu0 = torch.stack([orig[c].mean for c in old]).to(dev)
        zb, v_lg = {}, torch.empty(len(old), device=dev, dtype=torch.float64)
        for s in range(t):
            m = src == s
            zb[s] = self._cf_z(CF[s], mu0[m])
            v_lg[m] = self._cf_var(CF[s], zb[s])
        gen = torch.Generator().manual_seed(self._seed2(t, 90))
        rows = [torch.randint(n, (n,), generator=gen) for _ in range(NBOOT)]
        boot_step = [self.r2i_fit(Fo[r], Fn[r])[0](gs['press'][t - 1]) for r in rows]
        LB = torch.empty(NBOOT, len(old), dd, device=dev)
        for i, r in enumerate(rows):
            for s in range(t):
                m = src == s
                op = boot_step[i] if s == t - 1 else self.r2i_fit(Xs[s][r], Fn[r])[0](gs['press'][s])
                LB[i, m] = self.r2i_map(op, mu0[m])
        vb_lg = _tcov(LB, LB)
        log['time_s']['variance'] = time.time() - tic

        def variance(state, c_):
            """v_sh, k at the states (x_a) for the variant config c_ (closed form or bootstrap)."""
            xa = torch.stack([state[c][0].mean for c in old]).to(dev)
            if c_['var'] == 'boot':
                SB = torch.stack([self.r2i_map(op, xa) for op in boot_step])
                return _tcov(SB, SB), _tcov(SB, LB), vb_lg
            za = self._cf_z(CF[t - 1], xa)
            k = torch.empty_like(v_lg)
            for s in range(t):
                m = src == s
                k[m] = self._cf_cross(CF[t - 1], za[m], CF[s], zb[s])
            return self._cf_var(CF[t - 1], za), k, v_lg

        # pure chain (PRESS): prediction and its carried variance (a V + v_sh)
        chain_sh = {c: self.r2i_apply(ops['press'][t - 1], self.st['chain'][c][0]) for c in old}
        cv_sh, ck, _ = variance(self.st['chain'], DEF)
        V_chain = a * torch.tensor([self.st['chain'][c][1] for c in old], device=dev, dtype=torch.float64) + cv_sh

        seeds = [('', self._seed(t, 3))] + ([(f'@{k}', self._seed2(t, k)) for k in CA_EXTRA] if self.last else [])
        log['err'], log['g_by_variant'] = {}, {}
        tic = time.time()
        t_ca = 0.0
        for v, c_ in VARIANTS.items():
            f = c_['fit']
            state = self.st[v] if c_['rec'] else self.st['chain']
            step = ops[f][t - 1]
            if f == 'g_orc':  # oracle gamma of the step map on this variant's states (the edge t-1 -> t keeps its own)
                xs = torch.stack([state[c][0].mean for c in old]).to(dev)
                gs['g_orc']['step'], _ = self._argmin(lambda g: sq(of_press[t - 1](g), xs, mu_star), PRESS_GRID)
                step = of_press[t - 1](gs['g_orc']['step'])
            sh = {c: self.r2i_apply(step, state[c][0]) for c in old} if c_['rec'] else chain_sh
            lg = lg_press if f == 'press' else long_(f)
            M_sh = torch.stack([sh[c].mean for c in old]).to(dev)
            dl = torch.stack([lg[c].mean for c in old]).to(dev) - M_sh
            dn = dl.pow(2).sum(1)
            g_star = torch.where(dn > 0, ((mu_star - M_sh) * dl).sum(1) / dn.clamp_min(1e-30),
                                 torch.full_like(dn, 0.5)).clamp(0, 1).double()
            V = None
            if c_['lam'] == 'orc':
                g = g_star
            elif c_['lam'] == 1.0:
                g = torch.full_like(g_star, 0.5)
            else:
                assert f == 'press'
                if c_['rec']:
                    v_sh, k, vl = variance(state, c_)
                    Vs = torch.tensor([state[c][1] for c in old], device=dev, dtype=torch.float64)
                    V_sh = (a * Vs if c_['prop'] else 0) + v_sh
                else:
                    k, vl, V_sh = ck, v_lg, V_chain
                if not c_['k']:
                    k = torch.zeros_like(k)
                den = V_sh + vl - 2 * k
                g_prec = torch.where(den > 0, ((V_sh - k) / den.clamp_min(1e-30)).clamp(0, 1),
                                     torch.full_like(den, 0.5))
                g = torch.where(same, torch.zeros_like(g_prec), c_['lam'] * 0.5 + (1 - c_['lam']) * g_prec)
                V = g.pow(2) * vl + (1 - g).pow(2) * V_sh + 2 * g * (1 - g) * k
            g = torch.where(same, torch.zeros_like(g), g)
            fused = {}
            for i, c in enumerate(old):
                gi, L, S = float(g[i]), lg[c], sh[c]
                cov = {'mix': gi * L.cov + (1 - gi) * S.cov, 'sh': S.cov, 'lg': L.cov}[c_['cov']]
                fused[c] = Mom(gi * L.mean + (1 - gi) * S.mean, cov)
            log['g_by_variant'][v] = float(g[diff].mean()) if diff.any() else float('nan')
            log['err'][v] = float((torch.stack([fused[c].mean for c in old]).to(dev) - mu_star).pow(2).sum(1).mean())
            if c_['rec']:  # replaced at once (only this variant reads its state): one state per variant in memory
                self.st[v] = {**{c: (fused[c], float(V[i]) if V is not None else 0.0) for i, c in enumerate(old)},
                             **{c: (orig[c], 0.0) for c in new_cls}}
            tc = time.time()
            for tag, sd in seeds:
                self.fcs[v + tag] = self._ca(learner._network.fc, {**fused, **new}, sd)
            t_ca += time.time() - tc
            del fused, sh, lg
        tc = time.time()
        for k, st in (('c_r2i_press', chain_sh), ('a_press', lg_press)):
            log['err'][k] = float((torch.stack([st[c].mean for c in old]).to(dev) - mu_star).pow(2).sum(1).mean())
            for tag, sd in seeds:
                self.fcs[k + tag] = self._ca(learner._network.fc, {**{c: st[c] for c in old}, **new}, sd)
        if self.last:
            lin, wn = comp.linear_stats, comp.weak_nonlinear_stats
            for k, st in (('A', {c: lin[c] for c in lin}), ('c_a2', {c: wn[c] for c in wn})):
                for tag, sd in seeds:
                    self.fcs[k + tag] = self._ca(learner._network.fc, st, sd)
            ora = {c: ZGauss(m, cv, 1.0) for c, (m, cv) in oracle.items()}
            self.fcs['F'] = self._ca(learner._network.fc, {**ora, **new}, self._seed(t, 3))
        t_ca += time.time() - tc
        log['time_s']['variants'] = time.time() - tic - t_ca
        log['time_s']['ca'] = t_ca

        self.st['chain'] = {**{c: (chain_sh[c], float(V_chain[i])) for i, c in enumerate(old)},
                            **{c: (orig[c], 0.0) for c in new_cls}}
        log['gamma'] = gs
        log['a'] = a
        logging.info(f'[KADC-RF-ABL] task {t}: a={a:.3f} err={ {k: round(x, 3) for k, x in log["err"].items()} } '
                     f'g={ {k: round(x, 3) for k, x in log["g_by_variant"].items()} } '
                     f'time={ {k: round(x, 1) for k, x in log["time_s"].items()} }')
