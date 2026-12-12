"""KADC RF (post-hoc): drift compensation as a recursive filter (Recursive Anchor-Chain Fusion, clean pipeline).

Every old class c (introduced at task s) keeps a state (mu_hat, Sigma_hat, V). At task t, with C1 maps (ridge to
identity + intercept, gamma by PRESS) fitted on D_t:
  predict  mu_sh = E_{t-1->t}(mu_hat)          (step map on the state)
  observe  mu_lg = E_{s->t}(mu^(s))            (edge s -> t on the original statistics)
  update   mu_hat <- (1 - g) mu_sh + g mu_lg   (Sigma mixed with the same g)
Main method 'rf': g = 1/2 for every class and task (no hyperparameter). Extension 'rf_prec':
g = 1/2 * 1/2 + 1/2 * g_prec, g_prec = clip((V_sh - k) / (V_sh + V_lg - 2k), 0, 1), with the closed-form variance of
the ridge prediction (no bootstrap): v(x) = sigma^2 (1/n + h(x)), k = c_hat l_1(x_a)^T l_2(x_b);
V_sh = a V + v_1(x_a), V_lg = v_2(x_b), a = tr(M^T M) / d, V <- g^2 V_lg + (1-g)^2 V_sh + 2 g (1-g) k (Joseph form).
'rf_ivw' (lambda = 0) is the unshrunk gain, ablation only. s = t-1: both predictions coincide, g = 0.
Baselines on the same trajectory: 'acf' (pure chain fused with the anchor, w = 1/2, not recursive), the pure chain
'c_r2i_press', the anchor 'a_press'; at the last task SLDC 'A', 'c_a2' and the oracle 'F'. The oracle means are
computed at every task for the diagnostics only.
"""
import logging
import math
import time

import numpy as np
import torch

from models.kadc import Mom, PRESS_GRID
from models.kadc_racf import _spearman
from models.kadc_x1 import KADCX1, CA_EXTRA
from models.lbr import ZGauss


class KADCRF(KADCX1):
    def __init__(self, args, compensator, convnet):
        super().__init__(args, compensator, convnet)
        self.lam = float(args.get('racf_lambda', 0.5))
        self.gfix = args.get('rf_gamma')  # fixed gamma for every map instead of PRESS (None: PRESS)
        self.rule = {'rf': 1.0, 'rf_prec': self.lam, 'rf_ivw': 0.0}  # shrinkage of g_prec towards 1/2
        self.st = {}  # 'chain' (pure chain) and every filter variant: {class: (Mom, V)}

    @torch.no_grad()
    def _cf_fit(self, Xr, Yr, g):
        """Closed-form pieces of the C1 fit at gamma g (u = f / sqrt(d)): SVD of the centred inputs, residuals, sigma^2."""
        dev = self.device
        d = Xr.size(1)
        X, R = Xr.to(dev) / math.sqrt(d), (Yr.to(dev) - Xr.to(dev)) / math.sqrt(d)
        n = X.size(0)
        mx = X.mean(0)
        Xc, Rc = X - mx, R - R.mean(0)
        U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        keep = S > S[0] * 1e-6
        U, S, Vh = U[:, keep], S[keep], Vh[keep]
        f = S.pow(2) / (S.pow(2) + g)
        e = Rc - U @ (f[:, None] * (U.T @ Rc))
        dof = n - 1 - f.sum().item()  # df = 1 (intercept) + sum S^2 / (S^2 + g)
        return {'U': U, 'q': S / (S.pow(2) + g), 'Vh': Vh, 'mx': mx, 'e': e, 'n': n, 'd': d,
                's2': e.pow(2).sum().item() / dof if dof >= 1 else float('nan')}

    @staticmethod
    def _cf_z(F, x):
        """Coordinates of the smoothing vector l(x) = 1/n + U z(x): z = q * (Vh (x / sqrt(d) - mean))."""
        return F['q'] * ((x / math.sqrt(F['d']) - F['mx']) @ F['Vh'].T)

    @staticmethod
    def _cf_var(F, z):
        """Variance of the predicted point (f scale, trace over dims): d sigma^2 (1/n + h), h = ||z||^2."""
        return (F['d'] * F['s2'] * (1.0 / F['n'] + z.pow(2).sum(1))).double()

    @staticmethod
    def _cf_cross(F1, z1, F2, z2):
        """Cross-covariance of two fits on the same D_t: d c_hat l_1^T l_2, c_hat = <R_1, R_2>_F / n."""
        c = (F1['e'] * F2['e']).sum().item() / F1['n']
        return (F1['d'] * c * (1.0 / F1['n'] + ((z1 @ (F1['U'].T @ F2['U'])) * z2).sum(1))).double()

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
        log = {'task': t, 'n_train': int(Y.numel()), 'time_s': {}}
        self.task_log[t] = log
        orig = comp.original_stats
        new_cls = list(range(known, total))
        new = {c: orig[c] for c in new_cls}
        for c in new_cls:
            self.intro[c] = t
        self.last = t == data_manager.nb_tasks - 1
        fams = ['chain'] + list(self.rule)
        if t == 0:
            for v in fams:
                self.st[v] = {c: (orig[c], 0.0) for c in new_cls}
            return

        old = list(range(known))
        src = torch.tensor([self.intro[c] for c in old], device=dev)
        same = src == t - 1
        diff = ~same
        tic = time.time()
        oracle = self._oracle_stats(learner, data_manager)
        mu_star = torch.stack([oracle[c][0] for c in old])
        log['time_s']['oracle'] = time.time() - tic

        # C1 + PRESS on D_t: the step map t-1 -> t and the edges s -> t
        tic = time.time()
        ops, gs = {}, {}
        for s in range(t):
            of, press = self.r2i_fit(Xs[s], Fn)
            gfix = getattr(self, 'gfix', None)
            gs[s] = float(gfix) if gfix is not None else self._argmin(press, PRESS_GRID)[0]
            ops[s] = of(gs[s])
        step = ops[t - 1]
        d = step['B'].size(0)
        a = (torch.eye(d, device=dev) + step['B']).pow(2).sum().item() / d
        lg = {c: self.r2i_apply(ops[self.intro[c]], orig[c]) for c in old}
        sh = {v: {c: self.r2i_apply(step, self.st[v][c][0]) for c in old} for v in fams}
        log['time_s']['fit'] = time.time() - tic

        # closed-form variances: v_lg at x_b = mu^(s) under the fit s -> t, v_sh at x_a = state under the step fit
        tic = time.time()
        CF = {s: self._cf_fit(Xs[s], Fn, gs[s]) for s in range(t)}
        mu0 = torch.stack([orig[c].mean for c in old]).to(dev)
        v_lg = torch.empty(len(old), device=dev, dtype=torch.float64)
        zb = {}
        for s in range(t):
            m = src == s
            zb[s] = self._cf_z(CF[s], mu0[m])
            v_lg[m] = self._cf_var(CF[s], zb[s])
        v_sh, kk = {}, {}
        for v in fams:
            xa = torch.stack([self.st[v][c][0].mean for c in old]).to(dev)
            za = self._cf_z(CF[t - 1], xa)
            v_sh[v] = self._cf_var(CF[t - 1], za)
            kk[v] = torch.empty_like(v_lg)
            for s in range(t):
                m = src == s
                kk[v][m] = self._cf_cross(CF[t - 1], za[m], CF[s], zb[s])
        del CF
        log['time_s']['closed_form'] = time.time() - tic

        M_lg = torch.stack([lg[c].mean for c in old]).to(dev)

        def gain(v, rule):
            V_sh = a * torch.tensor([self.st[v][c][1] for c in old], device=dev, dtype=torch.float64) + v_sh[v]
            V_lg, k = v_lg, kk[v]
            den = V_sh + V_lg - 2 * k
            g_prec = torch.where(den > 0, ((V_sh - k) / den.clamp_min(1e-30)).clamp(0, 1), torch.full_like(den, 0.5))
            M_sh = torch.stack([sh[v][c].mean for c in old]).to(dev)
            dl = M_lg - M_sh
            dn = dl.pow(2).sum(1)
            g_star = torch.where(dn > 0, ((mu_star - M_sh) * dl).sum(1) / dn.clamp_min(1e-30),
                                 torch.full_like(dn, 0.5)).clamp(0, 1).double()
            g = torch.where(same, torch.zeros_like(g_prec), rule * 0.5 + (1 - rule) * g_prec)
            V = g.pow(2) * V_lg + (1 - g).pow(2) * V_sh + 2 * g * (1 - g) * k
            return {'g': g, 'g_prec': g_prec, 'g_star': g_star, 'V_sh': V_sh, 'V_lg': V_lg, 'k': k, 'V': V,
                    'M_sh': M_sh}

        def fuse(v, g):
            return {c: Mom(float(g[i]) * lg[c].mean + (1 - float(g[i])) * sh[v][c].mean,
                           float(g[i]) * lg[c].cov + (1 - float(g[i])) * sh[v][c].cov) for i, c in enumerate(old)}

        res = {v: gain(v, r) for v, r in self.rule.items()}
        fused = {v: fuse(v, res[v]['g']) for v in self.rule}
        fused['acf'] = fuse('chain', torch.where(same, 0.0, 0.5).double())  # = ACF / X1 mix_0.5 (s = t-1: equal)
        self.last_res = {v: {k: x[k].cpu() for k in ('g', 'g_prec', 'g_star')} for v, x in res.items()}

        # diagnostics (state of rf_prec): does the closed-form V rank the errors, does g_prec side with g*
        R = res['rf_prec']
        err_sh = (R['M_sh'] - mu_star).pow(2).sum(1).double()
        err_lg = (M_lg - mu_star).pow(2).sum(1).double()
        sw = torch.sign(R['g_prec'] - 0.5)[diff], torch.sign(R['g_star'] - 0.5)[diff]
        nz = (sw[0] != 0) & (sw[1] != 0)
        med = lambda x: float(x[torch.isfinite(x)].median()) if torch.isfinite(x).any() else float('nan')
        log['rf_diag'] = {
            'T1': {'spearman_Vsh_err': _spearman(R['V_sh'][diff], err_sh[diff]),
                   'spearman_Vlg_err': _spearman(v_lg[diff], err_lg[diff])},
            'T2': {'bias_sh': med((err_sh - R['V_sh']) / err_sh), 'bias_lg': med((err_lg - v_lg) / err_lg)},
            'T3': {'same_sign': float((sw[0] == sw[1])[nz].double().mean()) if nz.any() else float('nan'),
                   'n': int(nz.sum())},
            'a': a,
            'cls': {k: x.tolist() for k, x in (('s', src), ('g', R['g']), ('g_prec', R['g_prec']),
                                               ('g_star', R['g_star']), ('V_sh', R['V_sh']), ('V_lg', R['V_lg']),
                                               ('k', R['k']), ('err_sh', err_sh), ('err_lg', err_lg))}}
        log['g_by_variant'] = {v: {'mean': float(x['g'][diff].mean()) if diff.any() else float('nan'),
                                   'min': float(x['g'][diff].min()) if diff.any() else float('nan'),
                                   'max': float(x['g'][diff].max()) if diff.any() else float('nan')}
                               for v, x in res.items()}

        # CA, every configuration at every task (Avg); extra CA seeds at the last task
        cfgs = {**{v: fused[v] for v in ('rf', 'rf_prec', 'rf_ivw', 'acf')}, 'c_r2i_press': sh['chain'], 'a_press': lg}
        tic = time.time()
        seeds = [('', self._seed(t, 3))] + ([(f'@{k}', self._seed2(t, k)) for k in CA_EXTRA] if self.last else [])
        for k, st in cfgs.items():
            st = {**{c: st[c] for c in old}, **new}
            for tag, sd in seeds:
                self.fcs[k + tag] = self._ca(learner._network.fc, st, sd)
        if self.last:
            lin, wn = comp.linear_stats, comp.weak_nonlinear_stats
            for k, st in (('A', {c: lin[c] for c in lin}), ('c_a2', {c: wn[c] for c in wn})):
                for tag, sd in seeds:
                    self.fcs[k + tag] = self._ca(learner._network.fc, st, sd)
            ora = {c: ZGauss(m, cv, 1.0) for c, (m, cv) in oracle.items()}
            self.fcs['F'] = self._ca(learner._network.fc, {**ora, **new}, self._seed(t, 3))
        log['time_s']['ca'] = time.time() - tic
        log['err'] = {k: float(np.mean([(st[c].mean.to(dev) - mu_star[i]).pow(2).sum().item()
                                        for i, c in enumerate(old)])) for k, st in cfgs.items()}

        # state update: the pure chain keeps the prediction, every filter variant its updated estimate
        self.st['chain'] = {**{c: (sh['chain'][c], 0.0) for c in old}, **{c: (orig[c], 0.0) for c in new_cls}}
        for v in self.rule:
            self.st[v] = {**{c: (fused[v][c], float(res[v]['V'][i])) for i, c in enumerate(old)},
                          **{c: (orig[c], 0.0) for c in new_cls}}
        self.ops[t] = step
        log['gamma'] = gs
        D = log['rf_diag']
        logging.info(f'[KADC-RF] task {t}: a={a:.3f} T1 rho_sh={D["T1"]["spearman_Vsh_err"]:.2f} '
                     f'rho_lg={D["T1"]["spearman_Vlg_err"]:.2f} T3={D["T3"]["same_sign"]:.2f} '
                     f'g(rf_prec)={log["g_by_variant"]["rf_prec"]} err={ {k: round(x, 3) for k, x in log["err"].items()} } '
                     f'time={ {k: round(x, 1) for k, x in log["time_s"].items()} }')
