"""KADC R-ACF (post-hoc): recursive anchor-chain fusion with per-class weights, see my_run_out/kadc_racf/PROTOCOL.md.

Every old class c (introduced at task s) keeps a state (mu_hat, Sigma_hat, V), V an estimate of E||mu_hat - mu*||^2.
At task t, with C1 maps (ridge to identity + intercept, gamma by PRESS) fitted on D_t:
  short  the step map t-1 -> t applied to the state (recursive: the state is the fused estimate of task t-1);
  long   the edge s -> t (C2) applied to the original statistics of c.
v_sh, v_lg, k: traces of the bootstrap (cross-)covariances of the two predicted means, B refits by image at the chosen
gamma. V_sh = a V + v_sh (a = tr(M^T M) / d of the step map), V_lg = v_lg; the inverse-variance weight of the long
estimate is shrunk halfway to 0.5 (lambda = 0.5); lambda = 1 is ACF made recursive. s = t-1: short = long.
The oracle means (old-class training images under theta_t) are computed at every task for racf_orc and the
diagnostics only.
"""
import logging
import math
import time

import numpy as np
import torch

from models.kadc import Mom, PRESS_GRID
from models.kadc_x1 import KADCX1, CA_EXTRA
from models.lbr import ZGauss


def _rank(x):
    r = torch.empty_like(x)
    r[x.argsort()] = torch.arange(x.numel(), dtype=x.dtype, device=x.device)
    return r


def _spearman(x, y):
    if x.numel() < 3:
        return float('nan')
    rx, ry = _rank(x.double()), _rank(y.double())
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return (rx @ ry / (rx.norm() * ry.norm())).item()


def _tcov(A, B):
    """Trace of the cross-covariance over the bootstrap axis: A, B [nboot, C, d] -> [C] (float64)."""
    A, B = A.double(), B.double()
    return ((A - A.mean(0)) * (B - B.mean(0))).sum((0, 2)) / (A.size(0) - 1)


class KADCRACF(KADCX1):
    def __init__(self, args, compensator, convnet):
        super().__init__(args, compensator, convnet)
        self.lam = float(args.get('racf_lambda', 0.5))
        self.nboot = int(args.get('racf_B', 20))
        # recursive variants: lambda of the shrinkage, or 'orc' for the oracle weight
        self.rule = {'racf_eq': 1.0, 'racf': self.lam, 'racf_ivw': 0.0}
        if args.get('racf_sweep'):
            self.rule.update({f'racf_l{v:g}': v for v in (0.25, 0.75)})
        self.rule['racf_orc'] = 'orc'
        self.st = {}  # 'chain' (pure chain, not fused) and every recursive variant: {class: (Mom, V)}

    @torch.no_grad()
    def _cf_var(self, Xr, Yr, g, x0):
        """Closed form d sigma^2 h_c of the C1 fit at gamma g, at the points x0 [m, d] (f scale): diagnostics only."""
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
        if dof < 1:
            return torch.full((x0.size(0),), float('nan'), device=dev)
        z = (x0.to(dev) / math.sqrt(d) - mx) @ Vh.T
        h = 1.0 / n + (z.pow(2) * (S.pow(2) / (S.pow(2) + g).pow(2))).sum(1)
        return d * e.pow(2).sum() / dof * h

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
        fams = ['chain'] + list(self.rule)
        if t == 0:
            for v in fams:
                self.st[v] = {c: (orig[c], 0.0) for c in new_cls}
            return

        old = list(range(known))
        src = torch.tensor([self.intro[c] for c in old], device=dev)
        same = src == t - 1
        tic = time.time()
        oracle = self._oracle_stats(learner, data_manager)
        mu_star = torch.stack([oracle[c][0] for c in old])
        log['time_s']['oracle'] = time.time() - tic

        # step 1: the step map t-1 -> t and the edges s -> t, C1 + PRESS on D_t
        tic = time.time()
        ops, gs = {}, {}
        for s in range(t):
            of, press = self.r2i_fit(Xs[s], Fn)
            gs[s], _ = self._argmin(press, PRESS_GRID)
            ops[s] = of(gs[s])
        step = ops[t - 1]
        d = step['B'].size(0)
        a = (torch.eye(d, device=dev) + step['B']).pow(2).sum().item() / d

        # step 2: short (step map on each state) and long (edge on the original statistics)
        lg = {c: self.r2i_apply(ops[self.intro[c]], orig[c]) for c in old}
        sh = {v: {c: self.r2i_apply(step, self.st[v][c][0]) for c in old} for v in fams}
        log['time_s']['fit'] = time.time() - tic

        # step 3: bootstrap by image at the chosen gamma, both maps refitted
        tic = time.time()
        gen = torch.Generator().manual_seed(self._seed2(t, 90))
        mu0 = torch.stack([orig[c].mean for c in old]).to(dev)
        base = {v: torch.stack([self.st[v][c][0].mean for c in old]).to(dev) for v in fams}
        LB = torch.empty(self.nboot, len(old), d, device=dev)
        SB = {v: torch.empty_like(LB) for v in fams}
        for i in range(self.nboot):
            r = torch.randint(n, (n,), generator=gen)
            Fr = Fn[r]
            for s in range(t):
                op = self.r2i_fit(Xs[s][r], Fr)[0](gs[s])
                m = src == s
                LB[i, m] = self.r2i_map(op, mu0[m])
                if s == t - 1:
                    for v in fams:
                        SB[v][i] = self.r2i_map(op, base[v])
        v_lg = _tcov(LB, LB)
        v_sh = {v: _tcov(SB[v], SB[v]) for v in fams}
        kk = {v: _tcov(SB[v], LB) for v in fams}
        del LB, SB
        log['time_s']['bootstrap'] = time.time() - tic

        # steps 4-5: weights, fusion, state update
        M_lg = torch.stack([lg[c].mean for c in old]).to(dev)

        def weights(v, rule):
            V_sh = a * torch.tensor([self.st[v][c][1] for c in old], device=dev, dtype=torch.float64) + v_sh[v]
            V_lg, k = v_lg, kk[v]
            den = V_sh + V_lg - 2 * k
            w_ivw = torch.where(den > 0, ((V_sh - k) / den.clamp_min(1e-30)).clamp(0, 1), torch.full_like(den, 0.5))
            M_sh = torch.stack([sh[v][c].mean for c in old]).to(dev)
            dl = M_lg - M_sh
            dn = dl.pow(2).sum(1)
            w_star = torch.where(dn > 0, ((mu_star - M_sh) * dl).sum(1) / dn.clamp_min(1e-30),
                                 torch.full_like(dn, 0.5)).clamp(0, 1).double()
            if rule == 'orc':
                w = w_star.clone()
            else:
                w = rule * 0.5 + (1 - rule) * w_ivw
            w = torch.where(same, torch.zeros_like(w), w)  # s = t-1: short = long, take the short estimate
            V = w.pow(2) * V_lg + (1 - w).pow(2) * V_sh + 2 * w * (1 - w) * k
            return {'w': w, 'w_ivw': w_ivw, 'w_star': w_star, 'V_sh': V_sh, 'V_lg': V_lg, 'k': k, 'V': V, 'M_sh': M_sh}

        def fuse(v, w):
            out = {}
            for i, c in enumerate(old):
                wi, a_, h = float(w[i]), lg[c], sh[v][c]
                out[c] = Mom(wi * a_.mean + (1 - wi) * h.mean, wi * a_.cov + (1 - wi) * h.cov)
            return out

        res, fused = {}, {}
        for v, rule in self.rule.items():
            res[v] = weights(v, rule)
            fused[v] = fuse(v, res[v]['w'])
        res['acf_ivw'] = weights('chain', self.lam)
        fused['acf_ivw'] = fuse('chain', res['acf_ivw']['w'])
        fused['acf'] = fuse('chain', torch.full((len(old),), 0.5, dtype=torch.float64))  # = ACF / X1 mix_0.5
        self.last_res = {v: {k: x[k].cpu() for k in ('w', 'w_ivw', 'w_star')} for v, x in res.items()}

        # diagnostics on the state of racf (T1-T3, weights by age)
        tic = time.time()
        R = res['racf']
        err_sh = (R['M_sh'] - mu_star).pow(2).sum(1).double()
        err_lg = (M_lg - mu_star).pow(2).sum(1).double()
        cf_sh = self._cf_var(Xs[t - 1], Fn, gs[t - 1], base['racf']).double()
        cf_lg = torch.empty_like(cf_sh)
        for s in range(t):
            m = src == s
            cf_lg[m] = self._cf_var(Xs[s], Fn, gs[s], mu0[m]).double()
        diff = ~same
        sw = torch.sign(R['w_ivw'] - 0.5)[diff], torch.sign(R['w_star'] - 0.5)[diff]
        nz = (sw[0] != 0) & (sw[1] != 0)
        med = lambda x: float(x[torch.isfinite(x)].median()) if torch.isfinite(x).any() else float('nan')
        vs = v_sh['racf']
        log['racf_diag'] = {
            'T1': {'spearman_Vsh_err': _spearman(R['V_sh'], err_sh), 'spearman_Vlg_err': _spearman(v_lg, err_lg),
                   'spearman_Vsh_err_age2': _spearman(R['V_sh'][diff], err_sh[diff]),
                   'spearman_vsh_cf': _spearman(vs, cf_sh), 'spearman_vlg_cf': _spearman(v_lg, cf_lg),
                   'ratio_vsh_cf': med(vs / cf_sh), 'ratio_vlg_cf': med(v_lg / cf_lg)},
            'T2': {'bias_sh': med((err_sh - vs) / err_sh), 'bias_lg': med((err_lg - v_lg) / err_lg),
                   'bias_sh_V': med((err_sh - R['V_sh']) / err_sh)},
            'T3': {'same_sign': float((sw[0] == sw[1])[nz].double().mean()) if nz.any() else float('nan'),
                   'n': int(nz.sum())},
            'a': a,
            'cls': {k: x.tolist() for k, x in (('s', src), ('w', R['w']), ('w_ivw', R['w_ivw']), ('w_star', R['w_star']),
                                               ('V_sh', R['V_sh']), ('V_lg', R['V_lg']), ('k', R['k']),
                                               ('v_sh', vs), ('err_sh', err_sh), ('err_lg', err_lg),
                                               ('cf_sh', cf_sh), ('cf_lg', cf_lg))}}
        log['w_by_variant'] = {v: {'mean': float(x['w'][diff].mean()) if diff.any() else float('nan'),
                                   'min': float(x['w'][diff].min()) if diff.any() else float('nan'),
                                   'max': float(x['w'][diff].max()) if diff.any() else float('nan')}
                               for v, x in res.items()}
        log['time_s']['diag'] = time.time() - tic

        # step 6: CA, every variant at every task (Avg); extra CA seeds at the last task
        cfgs = {'acf': fused['acf'], 'acf_ivw': fused['acf_ivw'], **{v: fused[v] for v in self.rule},
                'c_r2i_press': sh['chain'], 'a_press': lg}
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

        # state update: the pure chain keeps the short estimate, every recursive variant its fused estimate
        V_chain = res['acf_ivw']['V_sh']
        self.st['chain'] = {**{c: (sh['chain'][c], float(V_chain[i])) for i, c in enumerate(old)},
                            **{c: (orig[c], 0.0) for c in new_cls}}
        for v in self.rule:
            self.st[v] = {**{c: (fused[v][c], float(res[v]['V'][i])) for i, c in enumerate(old)},
                          **{c: (orig[c], 0.0) for c in new_cls}}
        self.ops[t] = step
        log['gamma'] = gs
        D = log['racf_diag']
        logging.info(f'[KADC-RACF] task {t}: a={a:.3f} T1 rho_sh={D["T1"]["spearman_Vsh_err"]:.2f} '
                     f'rho_lg={D["T1"]["spearman_Vlg_err"]:.2f} T3={D["T3"]["same_sign"]:.2f} '
                     f'w(racf)={log["w_by_variant"]["racf"]} time={ {k: round(x, 1) for k, x in log["time_s"].items()} }')
