"""Latent world model for irregularly sampled, mostly-missing clinical block sequences
whose action gathers information.

Structure per stay, blocks t = 0..T-1:

    e        ~ Cat(K)                      static etiology latent (ablated away with K = 1)
    h_0      = f0(static, e)
    z_t      ~ p(z_t | h_t, e)             prior;  q(z_t | h_t, emb_t) posterior
    x_t      ~ N(dec_x(h_t, z_t, e))       only measured entries contribute
    m_t      ~ Bern(dec_m(h_t, z_t, e))    the measurement pattern is modelled, not imputed
    r_t      ~ Cat(W[e])   if a_t = 1      the workup result depends on etiology only
    y        ~ Bern(dec_y(...))            terminal outcome
    h_{t+1}  = GRU(h_t, [z_t, a_t, e, static])

`emb_t` is built from (x_t, m_t, a_{t-1}, r_{t-1}, static): the decision at block t sees
x_t but never the result of the workup ordered at t. That exclusion is the causal filter
constraint, and it is tested.

What this model does not do: remove confounding. Its transition is fitted on logged data,
so if clinicians act on information outside (h, z), imagined rollouts inherit that bias.
Bet 4 attacks it and Bet 5 bounds it; neither eliminates it.

Training/evaluation mismatch, and what Bet 6 does about it
----------------------------------------------------------
The ELBO above is *teacher-forced*: at every block it samples z from the posterior
q(z_t | h_t, emb_t), which has just seen x_t. Imagination is *open-loop*: it samples z
from the prior p(z_t | h_t, e) and never sees an observation again after block 0. Nothing
in the objective is evaluated on the path that produces the reported number, so a model
can fit every one-step conditional well and still produce a worthless T-step rollout --
which is exactly what was measured: every reconstruction-trained variant attenuated the
imagined policy contrast to 17% of truth while its reconstruction loss looked healthy.

Bet 6 closes the loop by adding a term evaluated on the open-loop path itself, under the
*logged* actions, supervised by the observed outcome. It is the value-equivalence
principle of Grimm et al. (NeurIPS 2020, arXiv:2011.03506) in its weakest honest form: a
model is asked to be right about the quantity planning reads out of it, not about the
observations. Only the factual action sequence is supervised -- supervising a
counterfactual one would be inventing data.

Bet 7 attacks the same gap from the representation side. A bisimulation metric (Zhang
et al., ICLR 2021, arXiv:2006.10742) makes latent distance equal outcome-relevant
behavioural distance, so dimensions that move the observations but not the outcome are
free to be discarded rather than spending capacity that the rollout then has to carry.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mtg.partC.world.config import WorldModelConfig


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, o))


def _gauss_kl(qm: torch.Tensor, qs: torch.Tensor, pm: torch.Tensor, ps: torch.Tensor) -> torch.Tensor:
    return (torch.log(ps / qs) + (qs**2 + (qm - pm) ** 2) / (2 * ps**2) - 0.5).sum(-1)


class GradientReversal(torch.autograd.Function):
    """Identity forward, negated-and-scaled gradient backward.

    Used by Bet 4: the adversary is trained to predict the action from the latent while
    the encoder is trained to make that impossible, so the latent keeps only the part of
    the action signal that severity already explains.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambd * grad, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    out: torch.Tensor = GradientReversal.apply(x, lambd)  # type: ignore[no-untyped-call]
    return out


def vicreg_terms(z: torch.Tensor, target_std: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Variance and covariance regularisation, plus the per-dimension standard deviation.

    Args:
        z: [N, D] representations.
        target_std: the per-dimension standard deviation the hinge pushes toward.

    Returns:
        `(variance_loss, covariance_loss, mean_per_dimension_std)`. The third value is a
        diagnostic, logged every epoch: if it falls toward zero the representation has
        collapsed, and a collapsed representation can still show a falling loss, which is
        why the brief requires it to be logged rather than inferred.
    """
    if z.shape[0] < 2:
        zero = z.sum() * 0.0
        return zero, zero, zero + target_std
    z = z - z.mean(0, keepdim=True)
    std = torch.sqrt(z.var(0) + 1e-6)
    var_loss = F.relu(target_std - std).mean()
    n, d = z.shape
    cov = (z.T @ z) / (n - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = (off**2).sum() / d
    return var_loss, cov_loss, std.mean()


class WorldModel(nn.Module):
    """RSSM with a static etiology latent and five independently ablatable design bets."""

    def __init__(self, obs_dim: int, n_results: int, static_dim: int, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.J, self.R, self.Sd = obs_dim, n_results, static_dim
        self.K = cfg.K if cfg.latent_etiology else 1
        self.use_e = cfg.latent_etiology
        self.stoch = cfg.stoch_dim
        h = cfg.hidden

        # `worked` (has a workup already happened) and the normalised block index are
        # explicit inputs. The off-policy estimators carry `worked` in their state and
        # recover the policy effect; the world model did not, so the action reached the
        # outcome only through five GRU steps and the imagined policy contrast came out
        # attenuated to 17% of truth. Diagnosed in docs/reports/P5_world_model.md.
        emb_in = 2 * obs_dim + 1 + (n_results + 1) + static_dim + 2
        self.embed = _mlp(emb_in, h, h)
        self.e_rnn = nn.GRU(h, h, batch_first=True)

        # Bet 2 bottleneck: the etiology head reads a deliberately narrow summary, so the
        # static latent cannot smuggle severity through into the cause.
        self.e_bottleneck: nn.Linear | None = None
        if cfg.bet2_anchor:
            self.e_bottleneck = nn.Linear(h, cfg.etiology_bottleneck)
            self.e_head = nn.Linear(cfg.etiology_bottleneck, self.K)
        else:
            self.e_head = nn.Linear(h, self.K)

        self.h0 = nn.Linear(static_dim + self.K, cfg.deter_dim)
        self.cell = nn.GRUCell(self.stoch + 1 + self.K + static_dim + 1, cfg.deter_dim)
        self.prior = _mlp(cfg.deter_dim + self.K, h, 2 * self.stoch)
        self.post = _mlp(cfg.deter_dim + h, h, 2 * self.stoch)

        feat = cfg.deter_dim + self.stoch + self.K
        self.feat_dim = feat
        self.dec_x = _mlp(feat, h, 2 * obs_dim)
        self.dec_m = _mlp(feat, h, obs_dim)
        self.dec_done = _mlp(feat + 1, h, 1)
        self.dec_y = _mlp(feat + 3, h, 1)
        self.dec_pib = _mlp(feat, h, 1)
        if self.use_e:
            self.W = nn.Parameter(torch.randn(self.K, n_results) * 0.1)
        else:
            self.dec_wres = _mlp(feat, h, n_results)

        # -- Bet 1: joint-embedding predictive dynamics
        if cfg.bet1_jepa:
            self.target_encoder = _mlp(emb_in, h, cfg.repr_dim)
            self.online_proj = _mlp(h, h, cfg.repr_dim)
            self.jepa_predictor = _mlp(feat + 1, h, cfg.repr_dim)
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)
            self._init_target()

        # -- Bet 2: two conditionally independent proxy groups, each predicting the cause
        if cfg.bet2_anchor:
            g = obs_dim // 2
            self.proxy_split = (g, obs_dim - g)
            self.proxy_a = _mlp(2 * g, h, self.K)
            self.proxy_b = _mlp(2 * (obs_dim - g), h, self.K)

        # -- Bet 3: value-of-information head
        if cfg.bet3_voi:
            self.voi_head = _mlp(feat, h, 1)

        # -- Bet 4: action adversary behind a gradient reversal layer
        if cfg.bet4_balance:
            self.action_adv = _mlp(cfg.deter_dim + self.stoch, h, 1)

        # Everything below is constructed last and only when its switch is on. Module
        # construction consumes the torch RNG in creation order, so appending here keeps
        # the initialisation of B2_recon and bets 1-4 bitwise identical to the runs
        # already in the registry; a new head inserted earlier would silently invalidate
        # every comparison against them.

        # -- Bet 5: bootstrapped outcome heads for epistemic spread
        if cfg.bet5_ensemble:
            self.dec_y_ens = nn.ModuleList(
                [_mlp(feat + 3, h, 1) for _ in range(cfg.ensemble_size)])

        # -- Bet 7: a value head, so bisimulation distance is measured in outcome units
        if cfg.bet7_bisim:
            self.value_head = _mlp(feat, h, 1)

    # ------------------------------------------------------------------ utils
    def _init_target(self) -> None:
        for tp, sp in zip(self.target_encoder.parameters(), self.embed.parameters(), strict=False):
            if tp.shape == sp.shape:
                tp.data.copy_(sp.data)

    @torch.no_grad()
    def update_target(self) -> None:
        """EMA update of the target encoder. Called once per optimiser step.

        The target branch is never trained by gradient; that stop-gradient plus the EMA is
        what prevents the trivial solution in which both branches emit a constant.
        """
        if not self.cfg.bet1_jepa:
            return
        d = self.cfg.ema_decay
        for tp, sp in zip(self.target_encoder.parameters(), self.embed.parameters(), strict=False):
            if tp.shape == sp.shape:
                tp.data.mul_(d).add_(sp.data, alpha=1 - d)

    @staticmethod
    def _split(o: torch.Tensor, min_std: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
        m, s = o.chunk(2, -1)
        return m, F.softplus(s) + min_std

    def _embed_inputs(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """Build the per-block encoder input, excluding the current block's workup result."""
        B, T, _ = b["X"].shape
        dev = b["X"].device
        a_prev = torch.cat([torch.zeros(B, 1, device=dev), b["A"][:, :-1]], 1).unsqueeze(-1)
        wr_prev = torch.cat(
            [torch.full((B, 1), self.R, dtype=torch.long, device=dev), b["WR"][:, :-1]], 1
        )
        wr_oh = F.one_hot(wr_prev, self.R + 1).float()
        s = b["S"].unsqueeze(1).expand(B, T, self.Sd)
        worked_prev = self._worked_prev(b["A"]).unsqueeze(-1)
        t_norm = (torch.arange(T, device=dev, dtype=torch.float32) / max(T - 1, 1))
        t_norm = t_norm.view(1, T, 1).expand(B, T, 1)
        return torch.cat([b["X"], b["M"], a_prev, wr_oh, s, worked_prev, t_norm], -1)

    @staticmethod
    def _worked_prev(a: torch.Tensor) -> torch.Tensor:
        """1 where a workup happened at a strictly earlier block, matching `long.worked`."""
        cum = torch.cumsum(a, dim=1)
        return torch.clamp(cum - a, max=1.0)

    def _embed(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.as_tensor(self.embed(self._embed_inputs(b)))

    def _e_sample(self, logits: torch.Tensor, hard: bool = True) -> torch.Tensor:
        if self.K == 1:
            return torch.ones(logits.shape[0], 1, device=logits.device)
        out: torch.Tensor = F.gumbel_softmax(logits, tau=1.0, hard=hard)
        return out

    def etiology_logits(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """Filtered etiology logits per block, q(e | o_<=t). Causal by construction."""
        emb = self._embed(b)
        seq, _ = self.e_rnn(emb)
        if self.e_bottleneck is not None:
            seq = self.e_bottleneck(seq)
        return torch.as_tensor(self.e_head(seq))

    def _belief_logits(self, e_logits_t: torch.Tensor) -> torch.Tensor:
        """The etiology logits that condition a rollout, selected by `cfg.belief_block`.

        `e_logits_t[:, -1]` is the *smoothed* belief q(e | o_0..o_{T-1}). Conditioning an
        imagined trajectory that starts at block 0 on it means conditioning a
        counterfactual on observations that, under the counterfactual policy, would not
        have been generated -- an anticausal leak that flatters the model. The GRU is
        causal, so `e_logits_t[:, 0]` is q(e | o_0) and carries no such leak.

        The default stays at -1 so results already in the registry keep their meaning;
        `belief_block = 0` is the admissible setting for E1 and the difference between the
        two is measured rather than assumed (EXP-21).
        """
        idx = self.cfg.belief_block
        if idx < 0:
            idx = e_logits_t.shape[1] + idx
        idx = max(0, min(idx, e_logits_t.shape[1] - 1))
        return e_logits_t[:, idx]

    @staticmethod
    def _bootstrap_weight(sid: torch.Tensor, member: int, keep_p: float) -> torch.Tensor:
        """A deterministic 0/1 subsample mask for one ensemble member.

        Derived from the stay id rather than drawn per minibatch: a freshly drawn mask
        would give every member a different 80% on every pass, so across epochs all
        members would converge on the same data and the ensemble spread would collapse to
        initialisation noise. Keyed on the id, a member's subsample is the same set of
        stays in every epoch and in every split.
        """
        mixed = (sid.to(torch.int64) * 2654435761 + member * 40503 + 12345) % 100003
        return (mixed.to(torch.float32) / 100003.0 < keep_p).to(torch.float32)

    def _y_logits(self, y_in: torch.Tensor) -> list[torch.Tensor]:
        """Outcome logits from every head: the single head, or the ensemble's members."""
        if self.cfg.bet5_ensemble:
            return [m(y_in).squeeze(-1) for m in self.dec_y_ens]
        return [self.dec_y(y_in).squeeze(-1)]

    # ------------------------------------------------------------- objective
    def loss(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        """Negative ELBO plus whichever bet terms are switched on.

        Returns:
            `(loss, stats)`. `stats` carries every diagnostic the phase gate needs,
            including the per-dimension representation standard deviation when Bet 1 is
            active and the adversary's action accuracy when Bet 4 is.
        """
        cfg = self.cfg
        X, M, A, V = b["X"], b["M"], b["A"], b["VALID"]
        B, T, _ = X.shape
        dev = X.device
        emb = self._embed(b)
        worked_prev = self._worked_prev(A)

        seq, _ = self.e_rnn(emb)
        e_feat = self.e_bottleneck(seq) if self.e_bottleneck is not None else seq
        e_logits_t = self.e_head(e_feat)
        e_last = self._belief_logits(e_logits_t)
        e_oh = self._e_sample(e_last)

        h = torch.tanh(self.h0(torch.cat([b["S"], e_oh], -1)))
        stats: dict[str, float] = {}
        nll = torch.zeros((), device=dev)
        kl_total = torch.zeros((), device=dev)
        jepa_loss = torch.zeros((), device=dev)
        adv_loss = torch.zeros((), device=dev)
        voi_loss = torch.zeros((), device=dev)
        reprs: list[torch.Tensor] = []
        bisim_feats: list[torch.Tensor] = []
        bisim_valid: list[torch.Tensor] = []
        adv_correct = adv_count = 0.0

        if cfg.bet1_jepa:
            with torch.no_grad():
                target_repr = self.target_encoder(self._embed_inputs(b))

        for t in range(T):
            v = V[:, t]
            pm, ps = self._split(self.prior(torch.cat([h, e_oh], -1)))
            qm, qs = self._split(self.post(torch.cat([h, emb[:, t]], -1)))
            kl = _gauss_kl(qm, qs, pm.detach(), ps.detach()) * cfg.kl_balance + _gauss_kl(
                qm.detach(), qs.detach(), pm, ps
            ) * (1 - cfg.kl_balance)
            kl_total = kl_total + (torch.clamp(kl, min=cfg.kl_free_nats) * v).sum()
            z = qm + qs * torch.randn_like(qs)
            feat = torch.cat([h, z, e_oh], -1)

            # observation likelihood on measured entries only
            xm, xs = self._split(self.dec_x(feat))
            ll_x = -(((X[:, t] - xm) / xs) ** 2 / 2 + torch.log(xs)) * M[:, t]
            recon_w = cfg.recon_weight_when_jepa if cfg.bet1_jepa else 1.0
            nll = nll - recon_w * (ll_x.sum(-1) * v).sum()
            ll_m = -F.binary_cross_entropy_with_logits(self.dec_m(feat), M[:, t], reduction="none")
            nll = nll - (ll_m.sum(-1) * v).sum()

            # workup result: conditional on the cause only, and only when one was ordered
            if self.use_e:
                logits_r = e_oh @ self.W
            else:
                logits_r = self.dec_wres(feat)
            observed = (b["WR"][:, t] < self.R).float() * A[:, t] * v
            if observed.sum() > 0:
                tgt = b["WR"][:, t].clamp(max=self.R - 1)
                nll = nll + (F.cross_entropy(logits_r, tgt, reduction="none") * observed).sum()

            nll = nll + (
                F.binary_cross_entropy_with_logits(
                    self.dec_done(torch.cat([feat, A[:, t : t + 1]], -1)).squeeze(-1),
                    b["DONE"][:, t], reduction="none") * v).sum()
            nll = nll + (
                F.binary_cross_entropy_with_logits(
                    self.dec_pib(feat).squeeze(-1), A[:, t],
                    reduction="none") * v * b["RISK"][:, t]).sum()

            worked_now = torch.clamp(worked_prev[:, t] + A[:, t], max=1.0).unsqueeze(-1)
            last = b["LAST"][:, t]
            if last.sum() > 0:
                y_in = torch.cat([feat, A[:, t : t + 1], b["DONE"][:, t : t + 1], worked_now], -1)
                w_teacher = cfg.decision_teacher_weight if cfg.bet6_decision else 1.0
                for member, logit_y in enumerate(self._y_logits(y_in)):
                    # Each ensemble member is fitted on its own fixed subsample of stays,
                    # so the spread between members is epistemic -- what the finite sample
                    # failed to pin down -- and not just optimiser noise.
                    w_y = last
                    if cfg.bet5_ensemble:
                        w_y = last * self._bootstrap_weight(
                            b["SID"], member, cfg.ensemble_bootstrap_p)
                    nll = nll + w_teacher * (F.binary_cross_entropy_with_logits(
                        logit_y, b["Y"], reduction="none") * w_y).sum()

            # -- Bet 1: predict the target representation of the next measured block
            if cfg.bet1_jepa and t + 1 < T:
                pred = self.jepa_predictor(torch.cat([feat, A[:, t : t + 1]], -1))
                tgt_r = target_repr[:, t + 1]
                w = V[:, t + 1]
                if cfg.mask_following:
                    # weight by how much was actually measured at t+1: the measurement
                    # pattern is the signal, so unmeasured blocks must not dominate.
                    w = w * (M[:, t + 1].mean(-1) > 0).float()
                jepa_loss = jepa_loss + (((pred - tgt_r) ** 2).sum(-1) * w).sum()
                reprs.append(self.online_proj(emb[:, t]))

            # -- Bet 4: adversary tries to recover the action from the latent
            if cfg.bet4_balance:
                rev = grad_reverse(torch.cat([h, z], -1), cfg.grl_lambda)
                logit_a = self.action_adv(rev).squeeze(-1)
                w = v * b["RISK"][:, t]
                if w.sum() > 0:
                    adv_loss = adv_loss + (F.binary_cross_entropy_with_logits(
                        logit_a, A[:, t], reduction="none") * w).sum()
                    adv_correct += float((((logit_a > 0).float() == A[:, t]).float() * w).sum())
                    adv_count += float(w.sum())

            # -- Bet 3: the model's own expected information gain about the cause
            if cfg.bet3_voi and self.use_e:
                bel = F.softmax(e_logits_t[:, t], -1)
                ent = -(bel.clamp_min(1e-8).log() * bel).sum(-1)
                pred_voi = self.voi_head(feat).squeeze(-1)
                voi_loss = voi_loss + ((pred_voi - ent.detach()) ** 2 * v).sum()

            if cfg.bet7_bisim:
                bisim_feats.append(feat)
                bisim_valid.append(v)

            h = self.cell(torch.cat([z, A[:, t : t + 1], e_oh, b["S"], worked_now], -1), h)

        n = V.sum().clamp_min(1.0)
        loss = (nll + kl_total) / n

        if cfg.bet1_jepa:
            loss = loss + cfg.jepa_weight * jepa_loss / n
            if reprs:
                z_all = torch.cat(reprs, 0)
                var_l, cov_l, mean_std = vicreg_terms(z_all, cfg.vicreg_target_std)
                loss = loss + cfg.vicreg_var_weight * var_l + cfg.vicreg_cov_weight * cov_l
                stats["repr_std"] = float(mean_std.detach())
                stats["vicreg_var"] = float(var_l.detach())
                stats["vicreg_cov"] = float(cov_l.detach())
            stats["jepa"] = float((jepa_loss / n).detach())

        # Filtered-belief consistency. `consistency_weight` was declared on the config and
        # implemented nowhere in this model -- the legacy `partC/rssm.py` had the term and
        # the rewrite dropped it while keeping the field. Without it the etiology head is
        # only ever trained at the block the ELBO reads, so q(e | o_0) is an untrained
        # by-product and `belief_block = 0` would have been testing a head nothing fitted.
        # Pulling each block's filtered belief toward the block the ELBO uses makes the
        # belief usable online, which is what a filter is for.
        if cfg.consistency_weight > 0 and self.K > 1:
            log_q_all = F.log_softmax(e_logits_t, -1)
            tgt = F.softmax(e_last.detach(), -1).unsqueeze(1)
            cons = -(tgt * log_q_all).sum(-1)
            cons_loss = (cons * V).sum() / n
            loss = loss + cfg.consistency_weight * cons_loss
            stats["belief_consistency"] = float(cons_loss.detach())

        if cfg.bet4_balance and adv_count > 0:
            loss = loss + cfg.balance_weight * adv_loss / n
            stats["adv_action_acc"] = adv_correct / adv_count

        if cfg.bet3_voi:
            loss = loss + cfg.voi_weight * voi_loss / n
            stats["voi"] = float((voi_loss / n).detach())

        # -- Bet 2: anchor the cause on observed results, and on two proxy groups
        if cfg.bet2_anchor and self.use_e:
            anchored = ((b["WR"] < self.R).float() * b["A"] * V).sum(1) > 0
            if bool(anchored.any()):
                first = torch.argmax(((b["WR"] < self.R).float() * b["A"] * V), dim=1)
                tgt = b["WR"][torch.arange(B, device=dev), first].clamp(max=self.K - 1)
                a_loss = (F.cross_entropy(e_last, tgt, reduction="none") * anchored.float()).sum()
                loss = loss + cfg.anchor_weight * a_loss / anchored.float().sum().clamp_min(1.0)
                stats["anchor"] = float((a_loss / anchored.float().sum().clamp_min(1.0)).detach())
            ga, _gb = self.proxy_split
            xa = torch.cat([X[:, :, :ga], M[:, :, :ga]], -1).mean(1)
            xb = torch.cat([X[:, :, ga:], M[:, :, ga:]], -1).mean(1)
            soft_e = F.softmax(e_last.detach(), -1)
            p_loss = (
                -(F.log_softmax(self.proxy_a(xa), -1) * soft_e).sum(-1).mean()
                - (F.log_softmax(self.proxy_b(xb), -1) * soft_e).sum(-1).mean()
            )
            loss = loss + cfg.proxy_weight * p_loss
            stats["proxy"] = float(p_loss.detach())

        # -- Bet 7: latent distance in outcome units, not observation units
        if cfg.bet7_bisim and bisim_feats:
            feats = torch.cat(bisim_feats, 0)
            wts = torch.cat(bisim_valid, 0)
            y_rep = b["Y"].repeat(len(bisim_feats))
            v_pred = self.value_head(feats).squeeze(-1)
            # The value head is what gives the metric its units: without it the only
            # outcome signal is the single terminal label, which is far too sparse to
            # define a distance between two states at block 2.
            val_loss = (F.binary_cross_entropy_with_logits(
                v_pred, y_rep, reduction="none") * wts).sum() / wts.sum().clamp_min(1.0)
            loss = loss + cfg.value_weight * val_loss

            perm = torch.randperm(feats.shape[0], device=dev)
            zi, zj = feats, feats[perm]
            wij = wts * wts[perm]
            # The on-policy bisimulation metric of Zhang et al. (ICLR 2021,
            # arXiv:2006.10742): ||phi(i) - phi(j)|| should equal the immediate reward gap
            # plus the discounted distance between the next-state distributions. Here the
            # reward proxy is the predicted outcome and the next-state distributions are
            # the two priors, compared by their 2-Wasserstein distance, which for
            # diagonal Gaussians is closed form.
            # Per dimension, not summed over them. An L1 sum over the 84-dimensional
            # feature made this term 1036 against a total loss of 9.6 -- 99% of the
            # objective -- so the model optimised latent geometry and all but ignored the
            # data, which is exactly what its 9.1 pp behavior gap and 0.33 recovered span
            # looked like.
            d_lat = (zi - zj).abs().mean(-1)
            d_val = (torch.sigmoid(v_pred) - torch.sigmoid(v_pred[perm])).abs().detach()
            hi, hj = zi[:, : cfg.deter_dim], zj[:, : cfg.deter_dim]
            ei, ej = zi[:, cfg.deter_dim + self.stoch :], zj[:, cfg.deter_dim + self.stoch :]
            pmi, psi = self._split(self.prior(torch.cat([hi, ei], -1)))
            pmj, psj = self._split(self.prior(torch.cat([hj, ej], -1)))
            w2 = ((((pmi - pmj) ** 2).mean(-1)
                   + ((psi - psj) ** 2).mean(-1)).sqrt().detach())
            target = d_val + cfg.bisim_gamma * w2
            bisim_loss = (((d_lat - target) ** 2) * wij).sum() / wij.sum().clamp_min(1.0)
            loss = loss + cfg.bisim_weight * bisim_loss
            stats["bisim"] = float(bisim_loss.detach())
            stats["value_bce"] = float(val_loss.detach())
            stats["bisim_latent_dist"] = float((d_lat * wij).sum().detach()
                                               / float(wij.sum().clamp_min(1.0)))

        # -- Bet 6: supervise the open-loop path, the one imagination actually walks
        if cfg.bet6_decision:
            dec_loss = torch.zeros((), device=dev)
            dec_n = torch.zeros((), device=dev)
            for _ in range(max(cfg.decision_samples, 1)):
                h_r = torch.tanh(self.h0(torch.cat([b["S"], e_oh], -1)))
                worked_r = torch.zeros(B, device=dev)
                for t in range(T):
                    if t < cfg.decision_warm_blocks:
                        # Warm start: the first blocks draw from the posterior, so the
                        # rollout begins from an informed latent. Used only to test why
                        # the pure open-loop term behaves as it does.
                        pm, ps = self._split(self.post(torch.cat([h_r, emb[:, t]], -1)))
                    else:
                        pm, ps = self._split(self.prior(torch.cat([h_r, e_oh], -1)))
                    # Sampled from the PRIOR beyond the warm blocks, with no posterior
                    # correction: the point of the term is that errors compound down this
                    # path, and a posterior sample would hide the compounding it exists
                    # to punish.
                    z_r = pm + ps * torch.randn_like(ps)
                    feat_r = torch.cat([h_r, z_r, e_oh], -1)
                    a_r = A[:, t : t + 1]
                    worked_now_r = torch.clamp(worked_r + A[:, t], max=1.0).unsqueeze(-1)
                    last_r = b["LAST"][:, t]
                    if last_r.sum() > 0:
                        y_in_r = torch.cat(
                            [feat_r, a_r, b["DONE"][:, t : t + 1], worked_now_r], -1)
                        for logit_y in self._y_logits(y_in_r):
                            dec_loss = dec_loss + (F.binary_cross_entropy_with_logits(
                                logit_y, b["Y"], reduction="none") * last_r).sum()
                        dec_n = dec_n + last_r.sum() * len(self._y_logits(y_in_r))
                    worked_r = torch.clamp(worked_r + A[:, t], max=1.0)
                    h_r = self.cell(
                        torch.cat([z_r, a_r, e_oh, b["S"], worked_now_r], -1), h_r)
            # Normalised by the same denominator as the rest of the objective. Dividing
            # by the number of terminal rows instead made this a per-terminal-row mean
            # while the teacher-forced outcome term inside `nll` is a sum over all rows,
            # so at decision_weight = 1.0 the open-loop term carried roughly five times
            # its intended weight -- measured 0.692 against a teacher-forced contribution
            # near 0.138 -- and the pre-registered weight meant something other than what
            # it said.
            dec_loss = dec_loss / (n * max(cfg.decision_samples, 1))
            loss = loss + cfg.decision_weight * dec_loss
            stats["decision"] = float(dec_loss.detach())
            stats["decision_rows"] = float(dec_n.detach())

        stats["nll"] = float((nll / n).detach())
        stats["kl"] = float((kl_total / n).detach())
        stats["loss"] = float(loss.detach())
        return loss, stats

    # ------------------------------------------------------------ diagnostics
    @torch.no_grad()
    def terminal_action_gap(self, b: dict[str, torch.Tensor]) -> dict[str, float]:
        """How much the outcome head moves when only the action inputs are flipped.

        This is the probe that would have caught the attenuation defect on day one. It
        holds the latent state fixed at its posterior value on each stay's terminal block
        and reads the outcome head twice: once with (a = 1, worked = 1) and once with
        (a = 0, worked = 0). If the two agree, no rollout of any length can produce a
        policy contrast, because the only channel from the action to the outcome is shut.

        Before the fix `worked` was not an input at all, so `worked_gap` was identically
        zero and `action_gap` alone carried the whole effect -- and the imagined contrast
        came out at 17% of truth while every other diagnostic passed. It is reported for
        every run, on real data as well as simulated, because it needs no ground truth.
        """
        self.eval()
        emb = self._embed(b)
        seq, _ = self.e_rnn(emb)
        e_feat = self.e_bottleneck(seq) if self.e_bottleneck is not None else seq
        e_oh = self._e_sample(self._belief_logits(self.e_head(e_feat)), hard=True)
        h = torch.tanh(self.h0(torch.cat([b["S"], e_oh], -1)))
        worked_prev = self._worked_prev(b["A"])
        B, T, _ = b["X"].shape
        gaps_a: list[torch.Tensor] = []
        gaps_w: list[torch.Tensor] = []
        for t in range(T):
            qm, _qs = self._split(self.post(torch.cat([h, emb[:, t]], -1)))
            feat = torch.cat([h, qm, e_oh], -1)
            last = b["LAST"][:, t]
            if last.sum() > 0:
                done = b["DONE"][:, t : t + 1]
                ones = torch.ones(B, 1, device=b["X"].device)
                zeros = torch.zeros(B, 1, device=b["X"].device)
                p11 = torch.sigmoid(self.dec_y(torch.cat([feat, ones, done, ones], -1)))
                p00 = torch.sigmoid(self.dec_y(torch.cat([feat, zeros, done, zeros], -1)))
                p10 = torch.sigmoid(self.dec_y(torch.cat([feat, ones, done, zeros], -1)))
                gaps_a.append((p10 - p00).squeeze(-1) * last)
                gaps_w.append((p11 - p10).squeeze(-1) * last)
            worked_now = torch.clamp(worked_prev[:, t] + b["A"][:, t], max=1.0).unsqueeze(-1)
            h = self.cell(
                torch.cat([qm, b["A"][:, t : t + 1], e_oh, b["S"], worked_now], -1), h)
        n_last = float(b["LAST"].sum().clamp_min(1.0))
        if not gaps_a:
            return {"terminal_action_gap": float("nan"), "terminal_worked_gap": float("nan")}
        a_gap = float(torch.stack(gaps_a).sum() / n_last)
        w_gap = float(torch.stack(gaps_w).sum() / n_last)
        return {
            "terminal_action_gap": a_gap,
            "terminal_worked_gap": w_gap,
            "terminal_total_gap": a_gap + w_gap,
        }

    # ------------------------------------------------------------- inference
    @torch.no_grad()
    def etiology_belief(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """Filtered belief over the cause at the final block, q(e | o_<=T)."""
        return F.softmax(self.etiology_logits(b)[:, -1], -1)

    @torch.no_grad()
    def imagine_risk(self, b: dict[str, torch.Tensor], policy: str, eps: float = 0.05,
                     n_samples: int = 64, pi_b: torch.Tensor | None = None,
                     seed: int | None = None, member: int | None = None) -> float:
        """Imagined terminal risk under a named policy, averaged over latent samples.

        Args:
            policy: "early", "never", "delay_usual", "behavior", or "logged".
                "logged" replays each stay's observed action sequence instead of sampling
                one. It is not an evaluation policy -- it is the cleanest available
                calibration check, because it removes the fitted propensity model from
                the comparison: any gap between imagined and observed risk under replay
                is the dynamics and the outcome head alone.
            eps: policy softening, matching the estimators the simulator scores against.
            pi_b: per-row behavior probabilities, required for "delay_usual".
            seed: when given, the imagination RNG is reset to it before sampling. Passing
                the SAME seed to two policies gives them common random numbers -- the same
                latent trajectories and the same termination draws -- so their difference
                is driven by the policy and not by sampling noise. Measured, one fixed
                model, 8 repeats at n_samples = 64: the Monte Carlo standard deviation of
                the E2 contrast falls from 0.114 pp to 0.088 pp, a 23% reduction, at no
                extra compute. It does not fall further because trajectories under
                different policies genuinely diverge once the actions differ; the residual
                is real policy divergence, not noise better coupling could remove.
            member: which ensemble outcome head to read. None averages over all of them;
                an integer selects one, which is how the epistemic spread is measured.

        Returns:
            P(Y = 1) under the imagined policy. The behavior-policy version of this is the
            calibration check: it must reproduce the observed risk within 2 pp, or nothing
            else the model says about counterfactual policies is worth reading.
        """
        B, T, _ = b["X"].shape
        dev = b["X"].device
        emb = self._embed(b)
        seq, _ = self.e_rnn(emb)
        e_feat = self.e_bottleneck(seq) if self.e_bottleneck is not None else seq
        e_logits = self._belief_logits(self.e_head(e_feat))

        def y_prob(y_in: torch.Tensor) -> torch.Tensor:
            if self.cfg.bet5_ensemble:
                if member is not None:
                    return torch.sigmoid(self.dec_y_ens[member](y_in)).squeeze(-1)
                stacked = torch.stack([torch.sigmoid(m(y_in)).squeeze(-1)
                                       for m in self.dec_y_ens])
                return stacked.mean(0)
            return torch.sigmoid(self.dec_y(y_in)).squeeze(-1)

        # Common random numbers, done without side effects. `torch.manual_seed` would
        # reset the process-wide generator, so an imagination call in the middle of a run
        # would silently reseed training and every draw afterwards; the state is saved and
        # restored around the loop instead.
        rng_state = torch.get_rng_state() if seed is not None else None
        if seed is not None:
            torch.manual_seed(int(seed))
        totals = []
        for _ in range(n_samples):
            e_oh = self._e_sample(e_logits)
            h = torch.tanh(self.h0(torch.cat([b["S"], e_oh], -1)))
            # Termination and outcome are taken in expectation rather than sampled: the
            # quantity of interest is a population risk, and sampling a Bernoulli
            # termination per stay adds variance without adding information.
            alive = torch.ones(B, device=dev)
            worked = torch.zeros(B, device=dev)
            risk_acc = torch.zeros(B, device=dev)
            for t in range(T):
                pm, ps = self._split(self.prior(torch.cat([h, e_oh], -1)))
                z = pm + ps * torch.randn_like(ps)
                feat = torch.cat([h, z, e_oh], -1)
                # `alive` is a survival *probability*, not an indicator, so multiplying
                # the action by it made `a` fractional -- every stay received a partial
                # workup, and `worked` accumulated fractions. The outcome head was fitted
                # on binary actions, so imagination was then evaluating it off
                # distribution, and because workup lowers risk the effect was a systematic
                # downward bias in every imagined risk. Survival belongs in the *weight*
                # on the risk accumulation below, where it already is, not in the action.
                at_risk = 1.0 - worked
                if policy == "logged":
                    p1 = b["A"][:, t]
                elif policy == "early":
                    p1 = torch.full((B,), eps, device=dev)
                    if t == 0:
                        p1 = torch.full((B,), 1 - eps, device=dev)
                elif policy == "never":
                    p1 = torch.full((B,), eps, device=dev)
                elif policy == "behavior":
                    p1 = torch.sigmoid(self.dec_pib(feat).squeeze(-1))
                elif policy == "delay_usual":
                    p1 = (torch.full((B,), eps, device=dev) if t == 0
                          else (pi_b[:, t] if pi_b is not None
                                else torch.sigmoid(self.dec_pib(feat).squeeze(-1))))
                else:
                    raise KeyError(policy)
                a = (b["A"][:, t] if policy == "logged"
                     else (torch.rand(B, device=dev) < p1).float()) * at_risk
                worked_now = torch.clamp(worked + a, max=1.0).unsqueeze(-1)
                p_done = torch.sigmoid(
                    self.dec_done(torch.cat([feat, a.unsqueeze(-1)], -1))).squeeze(-1)
                ones = torch.ones(B, 1, device=dev)
                zeros = torch.zeros(B, 1, device=dev)
                py_term = y_prob(torch.cat([feat, a.unsqueeze(-1), ones, worked_now], -1))
                # Terminating here contributes its outcome, weighted by the probability
                # the stay is still at risk of terminating at all.
                risk_acc = risk_acc + alive * p_done * py_term
                if t == T - 1:
                    # The horizon-end row is also a terminal row in training, with
                    # done = 0. Scoring it with the block's own latent keeps imagination
                    # on the distribution the outcome head was fitted on; scoring it with
                    # a zeroed latent does not, and cost 4.4 pp on the behavior check.
                    py_horizon = y_prob(
                        torch.cat([feat, a.unsqueeze(-1), zeros, worked_now], -1))
                    risk_acc = risk_acc + alive * (1 - p_done) * py_horizon
                worked = torch.clamp(worked + a, max=1.0)
                alive = alive * (1 - p_done)
                h = self.cell(
                    torch.cat([z, a.unsqueeze(-1), e_oh, b["S"], worked_now], -1), h)
            totals.append(risk_acc.mean())
        if rng_state is not None:
            torch.set_rng_state(rng_state)
        return float(torch.stack(totals).mean())

    @torch.no_grad()
    def replay_risk(self, b: dict[str, torch.Tensor], n_samples: int = 32,
                    seed: int | None = None) -> float:
        """Terminal risk along each stay's *factual* trajectory: filtered latent, logged actions.

        Distinct from `imagine_risk(policy="logged")`, and the distinction matters. That
        one replays the logged actions but samples the latent from the **prior**, so it
        never conditions on the observations the stay actually produced -- two stays with
        the same static covariates are indistinguishable to it. Measured consequence: on a
        1900-stay cohort the crude observed association between an early workup and death
        is **+8.7 pp**, and the prior-rollout replay reproduced **-0.2 pp** of it, because
        it had discarded the time-varying severity that drives both the treatment and the
        outcome.

        This version carries the posterior at every block, which is the right object for
        any question about what the model says regarding the stays that actually happened:
        calibration, and whether the latent carries the clinician's reasons for ordering.
        Counterfactual questions still go through `imagine_risk`, which must not see
        observations the counterfactual policy would have changed.
        """
        B, T, _ = b["X"].shape
        dev = b["X"].device
        rng_state = torch.get_rng_state() if seed is not None else None
        if seed is not None:
            torch.manual_seed(int(seed))

        emb = self._embed(b)
        seq, _ = self.e_rnn(emb)
        e_feat = self.e_bottleneck(seq) if self.e_bottleneck is not None else seq
        e_logits = self._belief_logits(self.e_head(e_feat))
        worked_prev = self._worked_prev(b["A"])

        totals = []
        for _ in range(n_samples):
            e_oh = self._e_sample(e_logits)
            h = torch.tanh(self.h0(torch.cat([b["S"], e_oh], -1)))
            alive = torch.ones(B, device=dev)
            risk = torch.zeros(B, device=dev)
            for t in range(T):
                qm, qs = self._split(self.post(torch.cat([h, emb[:, t]], -1)))
                z = qm + qs * torch.randn_like(qs)
                feat = torch.cat([h, z, e_oh], -1)
                a = b["A"][:, t]
                worked_now = torch.clamp(worked_prev[:, t] + a, max=1.0).unsqueeze(-1)
                p_done = torch.sigmoid(
                    self.dec_done(torch.cat([feat, a.unsqueeze(-1)], -1))).squeeze(-1)
                ones = torch.ones(B, 1, device=dev)
                zeros = torch.zeros(B, 1, device=dev)
                py = torch.sigmoid(self.dec_y(
                    torch.cat([feat, a.unsqueeze(-1), ones, worked_now], -1))).squeeze(-1)
                risk = risk + alive * p_done * py
                if t == T - 1:
                    py_h = torch.sigmoid(self.dec_y(
                        torch.cat([feat, a.unsqueeze(-1), zeros, worked_now], -1))).squeeze(-1)
                    risk = risk + alive * (1 - p_done) * py_h
                alive = alive * (1 - p_done)
                h = self.cell(
                    torch.cat([z, a.unsqueeze(-1), e_oh, b["S"], worked_now], -1), h)
            totals.append(risk.mean())
        if rng_state is not None:
            torch.set_rng_state(rng_state)
        return float(torch.stack(totals).mean())

    @torch.no_grad()
    def imagined_values(self, b: dict[str, torch.Tensor], policy: str, eps: float = 0.05,
                        n_samples: int = 32, seed: int | None = None
                        ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-block V and Q under an evaluation policy, for the doubly robust estimators.

        Returns `(V, Q)`, each `[B, T]`, in **value** space `E[1 - Y]` -- the convention
        `mtg.ope.core.wis` uses -- so the two compose without a sign being flipped in
        between. `V[:, t]` continues under `policy` from the *filtered* state at block t;
        `Q[:, t]` forces the stay's **logged** action at block t and continues under
        `policy` after it.

        This is what turns the world model from a separate number into a control variate.
        On its own an imagined rollout is not an identification strategy: its transition
        is fitted on logged data, so it inherits whatever confounding those transitions
        carry. Inside a doubly robust estimator it does not have to be right -- it only
        has to be *helpful*, because the importance-weighted residual corrects it, and the
        estimator stays consistent if either the model or the behavior policy is correct
        (Jiang & Li, ICML 2016, arXiv:1511.03722).
        """
        B, T, _ = b["X"].shape
        dev = b["X"].device
        rng_state = torch.get_rng_state() if seed is not None else None
        if seed is not None:
            torch.manual_seed(int(seed))

        emb = self._embed(b)
        seq, _ = self.e_rnn(emb)
        e_feat = self.e_bottleneck(seq) if self.e_bottleneck is not None else seq
        e_logits = self._belief_logits(self.e_head(e_feat))
        worked_prev = self._worked_prev(b["A"])

        # Filtered states, one per block: the posterior mean and the recurrent state that
        # produced it, both taken along the stay's OWN logged action sequence. A value
        # function has to be anchored on the state the stay was actually in.
        e_oh = self._e_sample(e_logits)
        h = torch.tanh(self.h0(torch.cat([b["S"], e_oh], -1)))
        filtered: list[tuple[torch.Tensor, torch.Tensor]] = []
        for t in range(T):
            qm, _qs = self._split(self.post(torch.cat([h, emb[:, t]], -1)))
            filtered.append((h.clone(), qm.clone()))
            worked_now = torch.clamp(worked_prev[:, t] + b["A"][:, t], max=1.0).unsqueeze(-1)
            h = self.cell(
                torch.cat([qm, b["A"][:, t : t + 1], e_oh, b["S"], worked_now], -1), h)

        V = torch.zeros(B, T, device=dev)
        Q = torch.zeros(B, T, device=dev)
        for t0 in range(T):
            h0_t, z0_t = filtered[t0]
            V[:, t0] = self._value_from(b, h0_t, z0_t, e_oh, worked_prev[:, t0], t0,
                                        policy, None, eps, n_samples)
            Q[:, t0] = self._value_from(b, h0_t, z0_t, e_oh, worked_prev[:, t0], t0,
                                        policy, b["A"][:, t0], eps, n_samples)
        if rng_state is not None:
            torch.set_rng_state(rng_state)
        return V, Q

    @torch.no_grad()
    def _value_from(self, b: dict[str, torch.Tensor], h_start: torch.Tensor,
                    z_start: torch.Tensor, e_oh: torch.Tensor, worked_start: torch.Tensor,
                    t0: int, policy: str, force_action: torch.Tensor | None,
                    eps: float, n_samples: int) -> torch.Tensor:
        """Expected `1 - Y` continuing from a given state, per stay.

        `force_action` pins the action at block `t0` only; every later block follows
        `policy`. Termination and outcome are taken in expectation rather than sampled,
        for the same reason as in `imagine_risk`: the quantity wanted is a conditional
        mean, and a Bernoulli draw adds variance without adding information.
        """
        B, T, _ = b["X"].shape
        dev = b["X"].device
        out = torch.zeros(B, device=dev)
        for _ in range(n_samples):
            h, z = h_start, z_start
            worked = worked_start.clone()
            alive = torch.ones(B, device=dev)
            risk = torch.zeros(B, device=dev)
            for t in range(t0, T):
                if t > t0:
                    pm, ps = self._split(self.prior(torch.cat([h, e_oh], -1)))
                    z = pm + ps * torch.randn_like(ps)
                feat = torch.cat([h, z, e_oh], -1)
                at_risk = 1.0 - worked
                if t == t0 and force_action is not None:
                    a = force_action * at_risk
                else:
                    if policy == "early":
                        p1 = torch.full((B,), 1 - eps if t == 0 else eps, device=dev)
                    elif policy == "never":
                        p1 = torch.full((B,), eps, device=dev)
                    elif policy == "delay_usual":
                        p1 = (torch.full((B,), eps, device=dev) if t == 0
                              else torch.sigmoid(self.dec_pib(feat).squeeze(-1)))
                    elif policy == "behavior":
                        p1 = torch.sigmoid(self.dec_pib(feat).squeeze(-1))
                    else:
                        raise KeyError(policy)
                    a = (torch.rand(B, device=dev) < p1).float() * at_risk
                worked_now = torch.clamp(worked + a, max=1.0).unsqueeze(-1)
                p_done = torch.sigmoid(
                    self.dec_done(torch.cat([feat, a.unsqueeze(-1)], -1))).squeeze(-1)
                ones = torch.ones(B, 1, device=dev)
                zeros = torch.zeros(B, 1, device=dev)
                py = torch.sigmoid(self.dec_y(
                    torch.cat([feat, a.unsqueeze(-1), ones, worked_now], -1))).squeeze(-1)
                risk = risk + alive * p_done * py
                if t == T - 1:
                    py_h = torch.sigmoid(self.dec_y(
                        torch.cat([feat, a.unsqueeze(-1), zeros, worked_now], -1))).squeeze(-1)
                    risk = risk + alive * (1 - p_done) * py_h
                worked = torch.clamp(worked + a, max=1.0)
                alive = alive * (1 - p_done)
                h = self.cell(
                    torch.cat([z, a.unsqueeze(-1), e_oh, b["S"], worked_now], -1), h)
            out = out + (1.0 - risk)  # value space: E[1 - Y]
        return out / max(n_samples, 1)

    @torch.no_grad()
    def imagine_risk_spread(self, b: dict[str, torch.Tensor], policy: str, eps: float = 0.05,
                            n_samples: int = 64, seed: int | None = None) -> dict[str, float]:
        """Per-member imagined risk under Bet 5, and the spread between members.

        Each member was fitted on its own fixed subsample of stays, so the spread here is
        an estimate of how much of the answer the finite sample failed to determine. It is
        reported beside, never added to, the marginal-sensitivity-model bounds: this is
        finite-sample uncertainty and those are identification uncertainty, and summing
        them would imply an exchange rate between the two that does not exist.
        """
        if not self.cfg.bet5_ensemble:
            point = self.imagine_risk(b, policy, eps=eps, n_samples=n_samples, seed=seed)
            return {"mean": point, "sd": float("nan"), "n_members": 1}
        vals = [self.imagine_risk(b, policy, eps=eps, n_samples=n_samples, seed=seed,
                                  member=m) for m in range(self.cfg.ensemble_size)]
        arr = torch.tensor(vals)
        return {
            "mean": float(arr.mean()),
            "sd": float(arr.std(unbiased=True)) if len(vals) > 1 else float("nan"),
            "n_members": len(vals),
        }
