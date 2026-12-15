"""B4 -- G-Net: g-computation with recurrent conditional models.

Li, Shahn, Lehman et al., "G-Net: a Recurrent Network Approach to G-Computation for
Counterfactual Prediction Under a Dynamic Treatment Regime", Proceedings of Machine
Learning for Health, PMLR 158, 2021; preprint arXiv:2003.10551.

The method in one line: fit p(covariates_{t+1} | history_t, a_t) and p(outcome | history)
with recurrent networks, then estimate the value of a treatment regime by Monte Carlo
simulation forward through those conditionals under the regime.

Why it is the right baseline here
---------------------------------
G-Net is the closest published thing to what this project proposes: a learned generative
model of a clinical trajectory, simulated forward to value a treatment strategy. The
difference the project has to justify is the *latent* state -- G-Net simulates in
observation space, so it must generate every covariate and every measurement indicator at
every block, while the world model simulates in a compressed latent and decodes only what
it needs. On sequences that are 14.7% observed, with one covariate 61% missing, that is a
real and testable difference rather than a stylistic one: G-Net has to spend capacity
generating a missingness pattern that the world model treats as a signal.

If the world model does not beat G-Net, the latent state is not earning its place, and the
paper has to say so.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from mtg.baselines.common import (
    BaselineResult,
    contrasts_for,
    history_input_dim,
    history_inputs,
    mlp,
    policy_prob,
    step_input,
    worked_prev,
)


class GNet(nn.Module):
    """Recurrent conditional models for every variable g-computation has to simulate."""

    def __init__(self, obs_dim: int, n_results: int, static_dim: int, hidden: int = 128,
                 deter: int = 64) -> None:
        super().__init__()
        self.J, self.R, self.Sd = obs_dim, n_results, static_dim
        self.deter = deter
        in_dim = history_input_dim(obs_dim, n_results, static_dim)
        # One recurrent core, used by both training and simulation. An `nn.GRU` for
        # training beside an `nn.GRUCell` for the rollout looks equivalent and is not:
        # they hold separate parameters, so the rollout would run on an untrained cell and
        # the baseline would lose for a reason that has nothing to do with G-Net.
        self.cell = nn.GRUCell(in_dim, deter)
        # Conditionals are all on [history, action]: that conditioning set is what makes
        # the simulation a g-computation rather than a forecast.
        self.dec_x = mlp(deter + 1, hidden, 2 * obs_dim)
        self.dec_m = mlp(deter + 1, hidden, obs_dim)
        self.dec_r = mlp(deter + 1, hidden, n_results)
        self.dec_done = mlp(deter + 1, hidden, 1)
        self.dec_y = mlp(deter + 3, hidden, 1)
        self.dec_pib = mlp(deter, hidden, 1)

    @staticmethod
    def _split(o: torch.Tensor, min_std: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
        m, s = o.chunk(2, -1)
        return m, F.softplus(s) + min_std

    def loss(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        """One-step conditional likelihoods, teacher forced on the observed history."""
        X, M, A, V = b["X"], b["M"], b["A"], b["VALID"]
        B, T, _ = X.shape
        inputs = history_inputs(b, self.R, self.Sd)
        h = torch.zeros(B, self.deter, device=X.device)
        wp = worked_prev(A)
        nll = torch.zeros((), device=X.device)

        for t in range(T):
            h = self.cell(inputs[:, t], h)
            v = V[:, t]
            ha = torch.cat([h, A[:, t : t + 1]], -1)

            # covariates at t+1 given history through t and the action taken at t
            if t + 1 < T:
                xm, xs = self._split(self.dec_x(ha))
                ll = -(((X[:, t + 1] - xm) / xs) ** 2 / 2 + torch.log(xs)) * M[:, t + 1]
                nll = nll - (ll.sum(-1) * V[:, t + 1]).sum()
                nll = nll + (F.binary_cross_entropy_with_logits(
                    self.dec_m(ha), M[:, t + 1], reduction="none").sum(-1) * V[:, t + 1]).sum()

            observed = (b["WR"][:, t] < self.R).float() * A[:, t] * v
            if observed.sum() > 0:
                nll = nll + (F.cross_entropy(
                    self.dec_r(ha), b["WR"][:, t].clamp(max=self.R - 1),
                    reduction="none") * observed).sum()

            nll = nll + (F.binary_cross_entropy_with_logits(
                self.dec_done(ha).squeeze(-1), b["DONE"][:, t], reduction="none") * v).sum()
            nll = nll + (F.binary_cross_entropy_with_logits(
                self.dec_pib(h).squeeze(-1), A[:, t],
                reduction="none") * v * b["RISK"][:, t]).sum()

            last = b["LAST"][:, t]
            if last.sum() > 0:
                worked_now = torch.clamp(wp[:, t] + A[:, t], max=1.0).unsqueeze(-1)
                y_in = torch.cat([h, A[:, t : t + 1], b["DONE"][:, t : t + 1], worked_now], -1)
                nll = nll + (F.binary_cross_entropy_with_logits(
                    self.dec_y(y_in).squeeze(-1), b["Y"], reduction="none") * last).sum()

        n = V.sum().clamp_min(1.0)
        loss = nll / n
        return loss, {"loss": float(loss.detach()), "nll": float((nll / n).detach())}

    @torch.no_grad()
    def imagine_risk(self, b: dict[str, torch.Tensor], policy: str, eps: float = 0.05,
                     n_samples: int = 64, seed: int | None = None) -> float:
        """Monte Carlo g-computation of terminal risk under a softened policy.

        Block 0 uses the observed baseline covariates -- g-computation conditions on
        measured baseline history and simulates only what comes after the first decision.
        Every later block's covariates and measurement pattern are drawn from the fitted
        conditionals, which is the part the world model does not have to do.

        Risk is accumulated exactly as `WorldModel.imagine_risk` accumulates it, including
        the horizon-end term, so any difference between the two numbers is a difference
        between the models and not between two accounting conventions.
        """
        B, T, J = b["X"].shape
        dev = b["X"].device
        rng_state = torch.get_rng_state() if seed is not None else None
        if seed is not None:
            torch.manual_seed(int(seed))

        totals = []
        for _ in range(n_samples):
            h = torch.zeros(B, self.deter, device=dev)
            x, m = b["X"][:, 0], b["M"][:, 0]
            a_prev = torch.zeros(B, device=dev)
            wr_prev = torch.full((B,), float(self.R), device=dev)
            worked = torch.zeros(B, device=dev)
            alive = torch.ones(B, device=dev)
            risk_acc = torch.zeros(B, device=dev)

            for t in range(T):
                inp = step_input(x, m, a_prev, wr_prev, b["S"], worked, t, T, self.R)
                h = self.cell(inp, h)
                pi_b = torch.sigmoid(self.dec_pib(h).squeeze(-1))
                p1 = policy_prob(policy, t, B, eps, dev,
                                 b["A"][:, t] if policy == "logged" else pi_b)
                at_risk = 1.0 - worked  # binary; survival weights the risk, not the action
                a = (b["A"][:, t] if policy == "logged"
                     else (torch.rand(B, device=dev) < p1).float()) * at_risk
                ha = torch.cat([h, a.unsqueeze(-1)], -1)
                worked_now = torch.clamp(worked + a, max=1.0)

                p_done = torch.sigmoid(self.dec_done(ha)).squeeze(-1)
                ones = torch.ones(B, 1, device=dev)
                zeros = torch.zeros(B, 1, device=dev)
                y_base = torch.cat([h, a.unsqueeze(-1)], -1)
                py_term = torch.sigmoid(self.dec_y(
                    torch.cat([y_base, ones, worked_now.unsqueeze(-1)], -1))).squeeze(-1)
                risk_acc = risk_acc + alive * p_done * py_term
                if t == T - 1:
                    py_h = torch.sigmoid(self.dec_y(
                        torch.cat([y_base, zeros, worked_now.unsqueeze(-1)], -1))).squeeze(-1)
                    risk_acc = risk_acc + alive * (1 - p_done) * py_h

                r_logits = self.dec_r(ha)
                drawn_r = torch.multinomial(F.softmax(r_logits, -1), 1).squeeze(-1).float()
                wr_prev = torch.where(a > 0, drawn_r, torch.full_like(drawn_r, float(self.R)))
                xm, xs = self._split(self.dec_x(ha))
                x = xm + xs * torch.randn_like(xs)
                m = (torch.rand(B, J, device=dev) < torch.sigmoid(self.dec_m(ha))).float()
                x = x * m
                a_prev, worked = a, worked_now
                alive = alive * (1 - p_done)
            totals.append(risk_acc.mean())

        if rng_state is not None:
            torch.set_rng_state(rng_state)
        return float(torch.stack(totals).mean())

    @torch.no_grad()
    def replay_risk(self, b: dict[str, torch.Tensor], n_samples: int = 32,
                    seed: int | None = None) -> float:
        """Terminal risk along each stay's factual trajectory: observed covariates, logged actions.

        G-Net's rollout samples every covariate from its fitted conditionals, which for a
        *factual* question throws away the observations the stay actually produced. Here
        the observed covariates are fed in directly, which is the same teacher-forced pass
        the model was trained on and the right object for calibration and for asking
        whether the model carries the clinician's reasons for ordering.
        """
        B, T, _ = b["X"].shape
        dev = b["X"].device
        del n_samples, seed  # deterministic: nothing is sampled on the factual path
        inputs = history_inputs(b, self.R, self.Sd)
        wp = worked_prev(b["A"])
        h = torch.zeros(B, self.deter, device=dev)
        alive = torch.ones(B, device=dev)
        risk = torch.zeros(B, device=dev)
        for t in range(T):
            h = self.cell(inputs[:, t], h)
            a = b["A"][:, t]
            ha = torch.cat([h, a.unsqueeze(-1)], -1)
            worked_now = torch.clamp(wp[:, t] + a, max=1.0).unsqueeze(-1)
            p_done = torch.sigmoid(self.dec_done(ha)).squeeze(-1)
            ones = torch.ones(B, 1, device=dev)
            zeros = torch.zeros(B, 1, device=dev)
            py = torch.sigmoid(self.dec_y(torch.cat([ha, ones, worked_now], -1))).squeeze(-1)
            risk = risk + alive * p_done * py
            if t == T - 1:
                py_h = torch.sigmoid(
                    self.dec_y(torch.cat([ha, zeros, worked_now], -1))).squeeze(-1)
                risk = risk + alive * (1 - p_done) * py_h
            alive = alive * (1 - p_done)
        return float(risk.mean())

    @torch.no_grad()
    def terminal_action_gap(self, b: dict[str, torch.Tensor]) -> dict[str, float]:
        """The same action-channel probe the world model reports, on the same definition."""
        B, T, _ = b["X"].shape
        dev = b["X"].device
        inputs = history_inputs(b, self.R, self.Sd)
        h = torch.zeros(B, self.deter, device=dev)
        ga: list[torch.Tensor] = []
        gw: list[torch.Tensor] = []
        for t in range(T):
            h = self.cell(inputs[:, t], h)
            last = b["LAST"][:, t]
            if last.sum() == 0:
                continue
            done = b["DONE"][:, t : t + 1]
            ones, zeros = torch.ones(B, 1, device=dev), torch.zeros(B, 1, device=dev)
            p11 = torch.sigmoid(self.dec_y(torch.cat([h, ones, done, ones], -1)))
            p10 = torch.sigmoid(self.dec_y(torch.cat([h, ones, done, zeros], -1)))
            p00 = torch.sigmoid(self.dec_y(torch.cat([h, zeros, done, zeros], -1)))
            ga.append((p10 - p00).squeeze(-1) * last)
            gw.append((p11 - p10).squeeze(-1) * last)
        if not ga:
            return {"terminal_action_gap": float("nan"), "terminal_worked_gap": float("nan")}
        n_last = float(b["LAST"].sum().clamp_min(1.0))
        a_gap = float(torch.stack(ga).sum() / n_last)
        w_gap = float(torch.stack(gw).sum() / n_last)
        return {"terminal_action_gap": a_gap, "terminal_worked_gap": w_gap,
                "terminal_total_gap": a_gap + w_gap}


def fit_gnet(long: pd.DataFrame, static: pd.DataFrame, obs_cols: list[str],
             static_cols: list[str], n_results: int, horizon: int, *,
             epochs: int = 200, patience: int = 20, lr: float = 3e-4, batch_size: int = 64,
             val_frac: float = 0.15, hidden: int = 128, deter: int = 64,
             imagine_samples: int = 64, data_seed: int = 0,
             model_seed: int = 0) -> BaselineResult:
    """Fit G-Net with the same split, optimiser, early stopping and gates as the world model.

    Holding the training protocol fixed is what makes the comparison about the model. A
    baseline tuned less carefully than the proposed method measures the tuning, not the
    architecture, so nothing here is allowed to differ except the model itself.
    """
    from mtg.partC.rssm import to_tensors
    from mtg.partC.world.train import _pin_threads, action_channel

    torch.manual_seed(model_seed)
    _pin_threads()
    rng = np.random.default_rng(data_seed)
    ids = static["stay_id"].to_numpy()
    val_ids = set(rng.choice(ids, max(int(len(ids) * val_frac), 1), replace=False))
    st_tr = static[~static["stay_id"].isin(val_ids)].reset_index(drop=True)
    st_va = static[static["stay_id"].isin(val_ids)].reset_index(drop=True)
    lg_tr = long[long["stay_id"].isin(st_tr["stay_id"])].reset_index(drop=True)
    lg_va = long[long["stay_id"].isin(st_va["stay_id"])].reset_index(drop=True)
    btr, norm = to_tensors(lg_tr, st_tr, obs_cols, static_cols, n_results, horizon)
    bva, _ = to_tensors(lg_va, st_va, obs_cols, static_cols, n_results, horizon, norm)

    model = GNet(len(obs_cols), n_results, len(static_cols), hidden=hidden, deter=deter)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    order_rng = np.random.default_rng(model_seed)
    n_train = btr["X"].shape[0]
    hist: list[dict[str, float]] = []
    best, best_state, bad = float("inf"), None, 0

    for epoch in range(epochs):
        model.train()
        perm = order_rng.permutation(n_train)
        tot, nb = 0.0, 0
        for i in range(0, n_train, batch_size):
            idx = torch.from_numpy(perm[i : i + batch_size])
            loss, _ = model.loss({k: v[idx] for k, v in btr.items()})
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        model.eval()
        with torch.no_grad():
            val_loss, _ = model.loss(bva)
        hist.append({"epoch": epoch, "train_loss": tot / max(nb, 1), "val_loss": float(val_loss)})
        if float(val_loss) < best - 1e-4:
            best, bad = float(val_loss), 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    pooled = {k: torch.cat([btr[k], bva[k]], 0) for k in btr}
    obs = float(pd.concat([st_tr, st_va])["y"].mean())
    imagined = model.imagine_risk(pooled, "behavior", n_samples=min(imagine_samples, 64),
                                  seed=model_seed)
    gaps = model.terminal_action_gap(pooled)
    n_im = min(imagine_samples, 64)
    r_early = model.imagine_risk(pooled, "early", n_samples=n_im, seed=model_seed)
    r_never = model.imagine_risk(pooled, "never", n_samples=n_im, seed=model_seed)
    span = abs(r_early - r_never)
    channel = action_channel(model, pooled, n_samples=n_im, seed=model_seed)
    replay = model.imagine_risk(pooled, "logged", n_samples=n_im, seed=model_seed)
    diagnostics: dict[str, Any] = {
        "epochs_run": len(hist),
        "val_loss_first": hist[0]["val_loss"],
        "val_loss_best": best,
        "val_loss_decreased": bool(best < hist[0]["val_loss"]),
        "observed_risk": obs,
        "imagined_risk_behavior": imagined,
        "behavior_check_abs_gap": abs(imagined - obs),
        "behavior_check_within_2pp": bool(abs(imagined - obs) <= 0.02),
        **gaps,
        "imagined_risk_early": r_early,
        "imagined_risk_never": r_never,
        "imagined_policy_span": span,  # reported, never gated on: this is |E2_rd|
        "logged_replay_risk": replay,
        "logged_replay_gap": abs(replay - obs),
        **channel,
        "action_channel_open": channel["action_channel"] != "shut",
        "n_train_stays": int(btr["X"].shape[0]),
        "n_val_stays": int(bva["X"].shape[0]),
    }
    return BaselineResult("B4_gnet", model, norm, hist, diagnostics)


def gnet_contrasts(model: GNet, batch: dict[str, torch.Tensor], eps: float = 0.05,
                   n_samples: int = 256, seed: int = 0) -> dict[str, float]:
    """The two estimands under GNet, through the shared definition in `common`."""
    return contrasts_for(model, batch, eps=eps, n_samples=n_samples, seed=seed)
