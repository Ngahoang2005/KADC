"""KADC ARC (post-hoc): Anchor, Resurrection, Chain, see my_run_out/kadc_arc/PROTOCOL.md.

Three estimates of an old class c (task s) under theta_t:
  chain        the chained ridge-to-identity maps (C1 + PRESS), as KADCX1;
  anchor       the edge s -> t applied to the original statistics, as KADCX1;
  resurrection K images of D_t nearest to c under theta_s (Mahalanobis), paired with z_k ~ N(mu_c, Sigma_c); the patch
               tokens are optimised so that f_theta_s(x~_k) ~ z_k with ||x~_k - x_k|| <= rho ||x_k||, then
               drift_k = f_theta_t(x~_k) - f_theta_s(x~_k), mu = mu_c + mean drift, Sigma = Cov(z + drift) + eps I.
The means are mixed per source s with w = argmin w^T C w over the simplex, C_pq = sum_c' <e_c'^p, e_c'^q> over the new
classes c' of task t held out one at a time (the last edges refitted without c', the resurrection of c' run on the
other images of D_t from its own statistics under theta_s). Sigma is the candidate in {anchor, resurrection, mean of
both} with the lowest held-out NLL of the images of c' (around their own mean); the chain covariance is never used.
No old-class image is used, except for the oracle diagnostics of the last task.
"""
import logging
import math
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from models.kadc import Mom, PRESS_GRID, _chol
from models.kadc_kf import KADCKF, _Sums, _paths, _qp_full
from models.kadc_x1 import KADCX1, CA_EXTRA
from models.lbr import ZGauss

# fixed before the first run (PROTOCOL.md)
RES_K = 150       # resurrected samples per class
RES_STEPS = 20    # Adam steps on the patch tokens
RES_LR = 0.05     # step size, relative to the RMS of the tokens of each image
RES_RHO = 0.5     # radius of the token perturbation, relative to ||x_k||
RES_BATCH = 50
EPS = 1e-2        # added to every transported covariance (= r2i_apply)
SIG = ('an', 'res', 'mid')


def _feat_from_tok(net, tok):
    """VisionTransformer.forward_features after patch_embed (no dist token, no global pool)."""
    x = torch.cat((net.cls_token.expand(tok.size(0), -1, -1), tok), dim=1)
    x = net.pos_drop(x + net.pos_embed)
    for blk in net.blocks:
        x = blk(x)
    return net.pre_logits(net.norm(x)[:, 0])


def _nll(Y, m, cov):
    """sum_i -log N(y_i; m, cov) up to the constant."""
    L = torch.linalg.cholesky(cov)
    r = torch.linalg.solve_triangular(L, (Y - m).T, upper=False)
    return 0.5 * (Y.size(0) * 2 * torch.log(torch.diagonal(L)).sum() + r.pow(2).sum()).item()


class KADCARC(KADCX1):
    def start_task(self, learner):
        super().start_task(learner)
        for p in self.snapnet.parameters():
            p.requires_grad_(False)
        self._buf['tok'] = []

    @torch.no_grad()
    def _collect(self, model_before, model_after, inputs, targets, indices):
        super()._collect(model_before, model_after, inputs, targets, indices)
        self._buf['tok'].append(self.snapnet.patch_embed(inputs).cpu())  # patch_embed has no LoRA: shared by every theta

    def _gen(self, t, s, c, held_out):
        return torch.Generator(device=self.device).manual_seed(self.seed * 10 ** 7 + t * 10 ** 6 + s * 10 ** 4
                                                               + c * 10 + int(held_out))

    def _resurrect(self, net_t, Xs_s, tok, cand, mu, cov, gen):
        """Statistics under theta_t of N(mu, cov) under theta_s (self.snapnet holds theta_s), from the images cand."""
        dev = self.device
        d = mu.numel()
        mu, cov = mu.to(dev), cov.to(dev)
        X = Xs_s[cand].to(dev)
        P = cov + cov.diagonal().mean() * torch.eye(d, device=dev)  # shrunk, cov alone is singular for n < d
        D = X - mu
        m2 = (D * torch.linalg.solve(P, D.T).T).sum(1)
        nb = cand[torch.argsort(m2)[:RES_K].cpu()]
        K = nb.numel()
        z = mu + torch.randn(K, d, device=dev, generator=gen) @ _chol(Mom(mu, cov), dev).T
        f0 = Xs_s[nb].to(dev)
        _, col = linear_sum_assignment(torch.cdist(f0, z).pow(2).cpu().numpy())
        z = z[torch.as_tensor(col, device=dev)]
        fs, ft, rel, mv, sq = [], [], [], [], []
        for i in range(0, K, RES_BATCH):
            x0 = tok[nb[i:i + RES_BATCH]].to(dev)
            zb = z[i:i + RES_BATCH]
            r = RES_RHO * x0.flatten(1).norm(dim=1)
            delta = torch.zeros_like(x0, requires_grad=True)
            opt = torch.optim.Adam([delta], lr=RES_LR * x0.pow(2).mean().sqrt().item())
            for _ in range(RES_STEPS):
                with torch.enable_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = (_feat_from_tok(self.snapnet, x0 + delta).float() - zb).pow(2).sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    n = delta.flatten(1).norm(dim=1)
                    delta.mul_((r / n.clamp(min=1e-12)).clamp(max=1.0)[:, None, None])
            with torch.no_grad():
                xt = x0 + delta
                a = _feat_from_tok(self.snapnet, xt)
                fs.append(a)
                ft.append(_feat_from_tok(net_t, xt))
                rel.append((a - zb).norm(dim=1) / (f0[i:i + RES_BATCH] - zb).norm(dim=1).clamp(min=1e-12))
                sq.append((a - zb).pow(2).sum(1))
                mv.append(delta.flatten(1).norm(dim=1) / x0.flatten(1).norm(dim=1))
        with torch.no_grad():
            drift = torch.cat(ft) - torch.cat(fs)
            y = z + drift
            g = Mom(mu + drift.mean(0), torch.cov(y.T) + EPS * torch.eye(d, device=dev))
        return g, {'fit': torch.cat(rel).mean().item(), 'move': torch.cat(mv).mean().item(),
                   'drift': drift.norm(dim=1).mean().item(),
                   'r': (torch.cat(sq).mean() / cov.diagonal().sum()).item()}  # E||f_s(x~) - z||^2 / tr Sigma

    def _process(self, learner, data_manager):
        t, comp, dev = learner._cur_task, self.comp, self.device
        known, total = learner._known_classes, learner._total_classes
        b = self._buf
        self._buf = None
        self.fcs = {}
        idx = torch.cat(b['idx'])
        Fo, Fn, Y, tok = [torch.cat(b[k])[idx] for k in ('fb', 'fa', 'y', 'tok')]  # the order of extract_features_before_after
        Xs = {k: torch.cat(b[k])[idx] for k in self.keys}
        Xs[t - 1] = Fo
        del b
        log = {'task': t, 'n_train': int(Y.numel()), 'time_s': {}}
        self.task_log[t] = log
        orig = comp.original_stats
        new_cls = list(range(known, total))
        new = {c: orig[c] for c in new_cls}
        for c in new_cls:
            self.intro[c] = t
        self.last = t == data_manager.nb_tasks - 1
        net_t = learner._network.convnet
        if t == 0:
            self.mem['c_r2i_press'] = dict(new)
            return
        if t == 1:  # the token path must reproduce forward_features
            with torch.no_grad():
                err = (_feat_from_tok(net_t, tok[:16].to(dev)) - Fn[:16].to(dev)).abs().max().item()
            log['tok_check'] = err
            assert err < 1e-2, f'token forward differs from forward_features by {err}'

        tic = time.time()
        old = list(range(known))
        ops_e, g_e = {}, {}  # edges k -> t; k = t-1 is the chain edge (Xs[t-1] = Fo)
        for k in range(t):
            of, pr = self.r2i_fit(Xs[k], Fn)
            g_e[k], _ = self._argmin(pr, PRESS_GRID)
            ops_e[k] = of(g_e[k])
        chain = {c: self.r2i_apply(ops_e[t - 1], self.mem['c_r2i_press'][c]) for c in old}
        anchored = {c: self.r2i_apply(ops_e[self.intro[c]], orig[c]) for c in old}
        log['gamma'] = g_e
        log['time_s']['fit'] = time.time() - tic

        # leave-one-class-out: errors of the means (anchor, chain, resurrection) and NLL of the covariance candidates
        tic = time.time()
        E_l = {}
        for c in new_cls:
            tr = Y != c
            E_l[c] = {k: self.r2i_fit(Xs[k][tr], Fn[tr])[0](g_e[k]) for k in range(t)}
        kf2 = {s: _Sums(len(_paths('2', s, t))) for s in range(t)}
        arc = {s: _Sums(len(_paths('2', s, t)) + 1) for s in range(t)}  # paths: anchor, [chain], resurrection
        nll = {s: dict.fromkeys(SIG, 0.0) for s in range(t)}
        res, diag_res = {}, {s: [] for s in range(t)}
        eye = torch.eye(Fn.size(1), device=dev)
        for s in range(t):
            self.snapnet.load_state_dict(self.snaps[s], strict=False)
            for c in old:
                if self.intro[c] == s:
                    res[c], dg = self._resurrect(net_t, Xs[s], tok, torch.arange(Y.numel()), orig[c].mean,
                                                 orig[c].cov, self._gen(t, s, c, False))
                    diag_res[s].append(dg)
            for c in new_cls:
                ho, tr = Y == c, Y != c
                yc = Fn[ho].mean(0).to(dev)
                xs = Xs[s][ho].to(dev)
                xc = xs.mean(0)[None]
                err, xr = {}, xc
                for k in range(s, t):
                    if k > s:
                        xr = self.r2i_map(self.ops[k], xr)
                    err[k] = self.r2i_map(E_l[c][k], xr)[0] - yc
                ks = _paths('2', s, t)
                kf2[s].add([err[k] for k in ks])
                cov_c = torch.cov(xs.T)
                g, _ = self._resurrect(net_t, Xs[s], tok, torch.nonzero(tr).flatten(), xc[0], cov_c,
                                       self._gen(t, s, c, True))
                arc[s].add([err[k] for k in ks] + [g.mean.to(dev) - yc])
                A = eye + E_l[c][s]['B']
                cand = {'an': A.T @ cov_c @ A + EPS * eye, 'res': g.cov.to(dev)}
                cand['mid'] = 0.5 * (cand['an'] + cand['res'])
                for k, cv in cand.items():
                    nll[s][k] += _nll(Fn[ho].to(dev), yc, cv)
        log['time_s']['loco'] = time.time() - tic

        W2 = {s: kf2[s].weights(0.0, 'simplex') for s in range(t)}
        W3 = {s: [float(x) for x in _qp_full(arc[s].C)] for s in range(t)}
        S3 = {s: min(SIG, key=lambda k: nll[s][k]) for s in range(t)}

        def sig(c, kind):
            if kind == 'an':
                return anchored[c].cov
            if kind == 'res':
                return res[c].cov
            return 0.5 * (anchored[c].cov.to(dev) + res[c].cov.to(dev))

        def means(c):
            s = self.intro[c]
            return [anchored[c].mean] + ([chain[c].mean] if s < t - 1 else []) + [res[c].mean]

        def arc_stats(w_of, sig_of):
            out = {}
            for c in old:
                m = sum(w * mm.to(dev) for w, mm in zip(w_of(self.intro[c]), means(c)))
                out[c] = Mom(m, sig(c, sig_of(self.intro[c])))
            return out

        cfgs = {
            'kf2': lambda: {c: KADCKF._mix_stats([(w, g) for w, g in zip(
                W2[self.intro[c]], [anchored[c]] + ([chain[c]] if self.intro[c] < t - 1 else []))]) for c in old},
            'arc': lambda: arc_stats(lambda s: W3[s], lambda s: S3[s]),
            'res': lambda: {c: res[c] for c in old},
            'arc_eq': lambda: arc_stats(lambda s: [1.0 / arc[s].K] * arc[s].K, lambda s: S3[s]),
            'arc_san': lambda: arc_stats(lambda s: W3[s], lambda s: 'an'),
        }

        if self.last:
            tic = time.time()
            oracle = self._oracle_stats(learner, data_manager)
            orc = {}
            for s in range(t):
                cls = [c for c in old if self.intro[c] == s]
                mu_star = torch.stack([oracle[c][0] for c in cls])
                tr_star = torch.stack([oracle[c][1].diagonal().sum() for c in cls])
                P = [torch.stack([means(c)[p].to(dev) for c in cls]) for p in range(arc[s].K)]
                Ct = np.array([[((P[p] - mu_star) * (P[q] - mu_star)).sum().item() for q in range(arc[s].K)]
                               for p in range(arc[s].K)])
                orc[s] = {'C_true': (Ct / len(cls)).tolist(), 'C_loco': (arc[s].C / len(new_cls)).tolist(),
                          'w_orc': [float(x) for x in _qp_full(Ct)],
                          'tr_ratio': {k: (torch.stack([sig(c, k).to(dev).diagonal().sum() for c in cls])
                                           / tr_star).mean().item() for k in SIG}}
            log['oracle'] = orc
            cfgs['arc_orc'] = lambda: arc_stats(lambda s: orc[s]['w_orc'], lambda s: S3[s])
            log['time_s']['oracle'] = time.time() - tic

        tic = time.time()
        seeds = [('', self._seed(t, 3))] + ([(f'@{k}', self._seed2(t, k)) for k in CA_EXTRA] if self.last else [])
        for v, make in cfgs.items():
            st = {**{c: x for c, x in sorted(make().items())}, **new}
            for tag, sd in (seeds[:1] if v == 'arc_orc' else seeds):
                self.fcs[v + tag] = self._ca(learner._network.fc, st, sd)
            del st
        if self.last:
            lin, wn = comp.linear_stats, comp.weak_nonlinear_stats
            for k, st in (('A', {c: lin[c] for c in lin}), ('c_a2', {c: wn[c] for c in wn})):
                for tag, sd in seeds:
                    self.fcs[k + tag] = self._ca(learner._network.fc, st, sd)
            ora = {c: ZGauss(m, cv, 1.0) for c, (m, cv) in oracle.items()}
            self.fcs['F'] = self._ca(learner._network.fc, {**ora, **new}, self._seed(t, 3))
            for k, st in (('c_r2i_press', chain), ('a_press', anchored)):
                self.fcs[k] = self._ca(learner._network.fc, {**{c: x for c, x in sorted(st.items())}, **new},
                                       self._seed(t, 3))
        log['time_s']['ca'] = time.time() - tic

        self.ops[t] = ops_e[t - 1]
        self.mem['c_r2i_press'] = {**chain, **new}
        log['w_kf2'], log['w_arc'], log['sig'] = W2, W3, S3
        log['nll'] = nll
        log['C_loco'] = {s: (arc[s].C / len(new_cls)).tolist() for s in range(t)}
        log['loco'] = {'num': {s: float(kf2[s].b[0]) for s in range(t) if kf2[s].K == 2},
                       'den': {s: float(kf2[s].G[0, 0]) for s in range(t) if kf2[s].K == 2}}
        log['res'] = {s: {k: float(np.mean([d[k] for d in v])) for k in ('fit', 'move', 'drift')}
                      for s, v in diag_res.items() if v}
        logging.info(f'[KADC-ARC] task {t}: w={ {s: [round(x, 2) for x in w] for s, w in W3.items()} } sig={S3} '
                     f'res={log["res"]} time={ {k: round(x, 1) for k, x in log["time_s"].items()} }')


KAPPA = 0.5  # gate on r_c, fixed before the first run (PROTOCOL.md)


class KADCARCG(KADCARC):
    """ARC without LOCO: a class whose resurrection fits (r_c < KAPPA) gets mu = mean of the three paths and
    Sigma = mean of anchor and resurrection; otherwise mu = mean of chain and anchor and Sigma = anchor.
    kf2 (LOCO of chain / anchor only, no resurrection) is kept as the gate against X1 and the reference."""

    def _process(self, learner, data_manager):
        t, comp, dev = learner._cur_task, self.comp, self.device
        known, total = learner._known_classes, learner._total_classes
        b = self._buf
        self._buf = None
        self.fcs = {}
        idx = torch.cat(b['idx'])
        Fo, Fn, Y, tok = [torch.cat(b[k])[idx] for k in ('fb', 'fa', 'y', 'tok')]  # the order of extract_features_before_after
        Xs = {k: torch.cat(b[k])[idx] for k in self.keys}
        Xs[t - 1] = Fo
        del b
        log = {'task': t, 'n_train': int(Y.numel()), 'time_s': {}}
        self.task_log[t] = log
        orig = comp.original_stats
        new_cls = list(range(known, total))
        new = {c: orig[c] for c in new_cls}
        for c in new_cls:
            self.intro[c] = t
        self.last = t == data_manager.nb_tasks - 1
        net_t = learner._network.convnet
        if t == 0:
            self.mem['c_r2i_press'] = dict(new)
            return
        if t == 1:  # the token path must reproduce forward_features
            with torch.no_grad():
                err = (_feat_from_tok(net_t, tok[:16].to(dev)) - Fn[:16].to(dev)).abs().max().item()
            log['tok_check'] = err
            assert err < 1e-2, f'token forward differs from forward_features by {err}'

        tic = time.time()
        old = list(range(known))
        ops_e, g_e = {}, {}
        for k in range(t):
            of, pr = self.r2i_fit(Xs[k], Fn)
            g_e[k], _ = self._argmin(pr, PRESS_GRID)
            ops_e[k] = of(g_e[k])
        chain = {c: self.r2i_apply(ops_e[t - 1], self.mem['c_r2i_press'][c]) for c in old}
        anchored = {c: self.r2i_apply(ops_e[self.intro[c]], orig[c]) for c in old}
        log['gamma'] = g_e
        log['time_s']['fit'] = time.time() - tic

        tic = time.time()  # kf2 only: chain / anchor errors of the held-out new classes
        kf2 = {s: _Sums(len(_paths('2', s, t))) for s in range(t)}
        for c in new_cls:
            ho, tr = Y == c, Y != c
            yc = Fn[ho].mean(0).to(dev)
            E_l = {k: self.r2i_fit(Xs[k][tr], Fn[tr])[0](g_e[k]) for k in range(t)}
            for s in range(t):
                xr = Xs[s][ho].mean(0).to(dev)[None]
                err = {s: self.r2i_map(E_l[s], xr)[0] - yc}
                for k in range(s + 1, t):
                    xr = self.r2i_map(self.ops[k], xr)
                err[t - 1] = self.r2i_map(E_l[t - 1], xr)[0] - yc
                kf2[s].add([err[k] for k in _paths('2', s, t)])
        W2 = {s: kf2[s].weights(0.0, 'simplex') for s in range(t)}
        log['time_s']['loco_kf2'] = time.time() - tic

        tic = time.time()
        res, dg = {}, {}
        for s in range(t):
            self.snapnet.load_state_dict(self.snaps[s], strict=False)
            for c in old:
                if self.intro[c] == s:
                    res[c], dg[c] = self._resurrect(net_t, Xs[s], tok, torch.arange(Y.numel()), orig[c].mean,
                                                    orig[c].cov, self._gen(t, s, c, False))
        gate = {c: dg[c]['r'] < KAPPA for c in old}
        log['time_s']['res'] = time.time() - tic

        def avg(gs):
            return sum(g.to(dev) for g in gs) / len(gs)

        def arcg(c, on):
            if on:
                return Mom(avg([chain[c].mean, anchored[c].mean, res[c].mean]), avg([anchored[c].cov, res[c].cov]))
            return Mom(avg([chain[c].mean, anchored[c].mean]), anchored[c].cov)

        cfgs = {
            'kf2': lambda: {c: KADCKF._mix_stats([(w, g) for w, g in zip(
                W2[self.intro[c]], [anchored[c]] + ([chain[c]] if self.intro[c] < t - 1 else []))]) for c in old},
            'arcg': lambda: {c: arcg(c, gate[c]) for c in old},
            'avg3': lambda: {c: arcg(c, True) for c in old},   # gate always open
            'avg2': lambda: {c: arcg(c, False) for c in old},  # gate always closed
            'res': lambda: {c: res[c] for c in old},
        }
        if self.last:
            tic = time.time()
            oracle = self._oracle_stats(learner, data_manager)
            mse = {}
            for k, make in (('chain', lambda c: chain[c].mean), ('anchor', lambda c: anchored[c].mean),
                            ('res', lambda c: res[c].mean), ('arcg', lambda c: arcg(c, gate[c]).mean)):
                e = {c: (make(c).to(dev) - oracle[c][0]).pow(2).sum().item() for c in old}
                mse[k] = {'open': float(np.mean([e[c] for c in old if gate[c]] or [np.nan])),
                          'closed': float(np.mean([e[c] for c in old if not gate[c]] or [np.nan]))}
            tr_star = {c: oracle[c][1].diagonal().sum().item() for c in old}
            log['oracle'] = {'mse': mse, 'tr_ratio': {
                'an': float(np.mean([anchored[c].cov.diagonal().sum().item() / tr_star[c] for c in old])),
                'res': float(np.mean([res[c].cov.diagonal().sum().item() / tr_star[c] for c in old]))}}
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
            for k, st in (('c_r2i_press', chain), ('a_press', anchored)):
                self.fcs[k] = self._ca(learner._network.fc, {**{c: x for c, x in sorted(st.items())}, **new},
                                       self._seed(t, 3))
        log['time_s']['ca'] = time.time() - tic

        self.ops[t] = ops_e[t - 1]
        self.mem['c_r2i_press'] = {**chain, **new}
        log['w_kf2'] = W2
        log['loco'] = {'num': {s: float(kf2[s].b[0]) for s in range(t) if kf2[s].K == 2},
                       'den': {s: float(kf2[s].G[0, 0]) for s in range(t) if kf2[s].K == 2}}
        log['res'] = {str(c): dg[c] for c in old}
        log['gate_open'] = float(np.mean([gate[c] for c in old]))
        r = np.array([dg[c]['r'] for c in old])
        logging.info(f'[KADC-ARCG] task {t}: open={log["gate_open"]:.2f} r: median={np.median(r):.3f} '
                     f'min={r.min():.3f} max={r.max():.3f} time={ {k: round(x, 1) for k, x in log["time_s"].items()} }')
