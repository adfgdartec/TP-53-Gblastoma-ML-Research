"""B5 -- Counterfactual Recurrent Network: adversarially balanced sequential representations.

Bica, Alaa, Jordon & van der Schaar, "Estimating Counterfactual Treatment Outcomes over
Time Through Adversarially Balanced Representations", ICLR 2020; arXiv:2002.04083.

The method in one line: an encoder builds a representation of patient history that a
domain-adversarial classifier cannot use to predict the treatment, which removes the
association between history and treatment assignment that time-varying confounding
creates; a decoder then maps that representation plus a *planned* treatment sequence to
the outcome.

What separates it from B4 and from the world model
--------------------------------------------------
G-Net (B4) simulates covariates forward and reads an outcome off the simulated trajectory.
CRN never simulates a covariate: it regresses the outcome directly on (balanced history,
planned treatment sequence). That makes it immune to the compounding covariate-simulation
error that both G-Net and a latent rollout accumulate, and it is why CRN is the right
challenger for the specific claim that a *generative* model is needed here at all. If a
direct regression on the treatment sequence matches a rollout, the rollout is decoration.

CRN is also the honest reference for Bet 4, which uses the same gradient-reversal
mechanism inside the world model. Bet 4 versus its own ablation shows the mechanism does
something; Bet 4 versus CRN shows whether putting it inside a latent model beats the
published way of using it.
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
)
from mtg.partC.world.model import grad_reverse


class CRN(nn.Module):
    """Balanced encoder plus a treatment-sequence decoder."""

    def __init__(self, obs_dim: int, n_results: int, static_dim: int, hidden: int = 128,
                 deter: int = 64) -> None:
        super().__init__()
        self.J, self.R, self.Sd = obs_dim, n_results, static_dim
        self.deter = deter
        self.encoder = nn.GRU(history_input_dim(obs_dim, n_results, static_dim), deter,
                              batch_first=True)
        # The adversary sits behind a gradient reversal layer: it is trained to recover
        # the treatment from the representation while the encoder is trained to make that
        # impossible. Its accuracy is the diagnostic -- an adversary that never learned
        # anything would make balancing look successful for the wrong reason.
        self.treat_adv = mlp(deter, hidden, 1)
        self.dec_pib = mlp(deter, hidden, 1)
        # Decoder input per block: the planned action, whether a workup has already
        # happened, and the normalised block index. No covariates: that absence is the
        # method, not an omission.
        self.dec_cell = nn.GRUCell(3, deter)
        self.dec_done = mlp(deter, hidden, 1)
        self.dec_y = mlp(deter + 1, hidden, 1)

    def _encode(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        out, _ = self.encoder(history_inputs(b, self.R, self.Sd))
        return torch.as_tensor(out)

    def _rollout(self, phi0: torch.Tensor, actions: torch.Tensor,
                 horizon: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Roll the decoder over a treatment sequence; return done logits, y logits, worked."""
        B = phi0.shape[0]
        dev = phi0.device
        g = phi0
        worked = torch.zeros(B, device=dev)
        dones, ys, workeds = [], [], []
        for t in range(horizon):
            a = actions[:, t]
            tn = torch.full((B,), t / max(horizon - 1, 1), device=dev)
            g = self.dec_cell(torch.stack([a, worked, tn], -1), g)
            worked_now = torch.clamp(worked + a, max=1.0)
            dones.append(self.dec_done(g).squeeze(-1))
            ys.append(self.dec_y(torch.cat([g, worked_now.unsqueeze(-1)], -1)).squeeze(-1))
            workeds.append(worked_now)
            worked = worked_now
        return torch.stack(dones, 1), torch.stack(ys, 1), torch.stack(workeds, 1)

    def loss(self, b: dict[str, torch.Tensor], grl_lambda: float = 1.0
             ) -> tuple[torch.Tensor, dict[str, float]]:
        """Outcome and termination likelihood, plus the adversarial balancing term."""
        A, V = b["A"], b["VALID"]
        B, T, _ = b["X"].shape
        phi = self._encode(b)
        dones, ys, _ = self._rollout(phi[:, 0], A, T)

        nll = (F.binary_cross_entropy_with_logits(
            dones, b["DONE"], reduction="none") * V).sum()
        last = b["LAST"]
        y_rep = b["Y"].unsqueeze(1).expand(B, T)
        nll = nll + (F.binary_cross_entropy_with_logits(
            ys, y_rep, reduction="none") * last).sum()
        nll = nll + (F.binary_cross_entropy_with_logits(
            self.dec_pib(phi).squeeze(-1), A, reduction="none") * V * b["RISK"]).sum()

        w = V * b["RISK"]
        adv_logit = self.treat_adv(grad_reverse(phi, grl_lambda)).squeeze(-1)
        adv = (F.binary_cross_entropy_with_logits(adv_logit, A, reduction="none") * w).sum()
        acc = float((((adv_logit > 0).float() == A).float() * w).sum() / w.sum().clamp_min(1.0))

        n = V.sum().clamp_min(1.0)
        loss = (nll + adv) / n
        return loss, {"loss": float(loss.detach()), "nll": float((nll / n).detach()),
                      "adv_treat_acc": acc}

    @torch.no_grad()
    def imagine_risk(self, b: dict[str, torch.Tensor], policy: str, eps: float = 0.05,
                     n_samples: int = 64, seed: int | None = None) -> float:
        """Terminal risk under a softened policy, by decoding sampled treatment sequences.

        Risk is accumulated with the same done-weighted convention as the world model and
        G-Net, including the horizon-end term. Only the treatment draws are random here --
        there are no covariates to sample -- so CRN's Monte Carlo error is far smaller
        than a generative rollout's at equal `n_samples`, which is a property of the
        method and is reported rather than equalised away.
        """
        B, T, _ = b["X"].shape
        dev = b["X"].device
        rng_state = torch.get_rng_state() if seed is not None else None
        if seed is not None:
            torch.manual_seed(int(seed))

        phi = self._encode(b)
        A_obs = b["A"]
        pi_b_all = torch.sigmoid(self.dec_pib(phi).squeeze(-1))
        totals = []
        for _ in range(n_samples):
            worked = torch.zeros(B, device=dev)
            acts = []
            for t in range(T):
                p1 = policy_prob(policy, t, B, eps, dev,
                                 A_obs[:, t] if policy == "logged" else pi_b_all[:, t])
                a = (A_obs[:, t] if policy == "logged"
                     else (torch.rand(B, device=dev) < p1).float()) * (1.0 - worked)
                acts.append(a)
                worked = torch.clamp(worked + a, max=1.0)
            actions = torch.stack(acts, 1)
            dones, ys, _ = self._rollout(phi[:, 0], actions, T)
            p_done, py = torch.sigmoid(dones), torch.sigmoid(ys)
            alive = torch.ones(B, device=dev)
            risk = torch.zeros(B, device=dev)
            for t in range(T):
                risk = risk + alive * p_done[:, t] * py[:, t]
                if t == T - 1:
                    risk = risk + alive * (1 - p_done[:, t]) * py[:, t]
                alive = alive * (1 - p_done[:, t])
            totals.append(risk.mean())
        if rng_state is not None:
            torch.set_rng_state(rng_state)
        return float(torch.stack(totals).mean())

    @torch.no_grad()
    def replay_risk(self, b: dict[str, torch.Tensor], n_samples: int = 32,
                    seed: int | None = None) -> float:
        """Terminal risk decoding each stay's logged action sequence from its own representation.

        CRN needs no separate factual path: its decoder never consumes a covariate, so the
        stay's observed history reaches the prediction only through the encoder
        representation, and that representation is present whichever action sequence is
        decoded. The distinction that matters for the world model and for G-Net -- whether
        the rollout re-samples observations it should have conditioned on -- does not
        arise here, which is one of the method's genuine advantages.
        """
        return self.imagine_risk(b, "logged", n_samples=1, seed=seed)

    @torch.no_grad()
    def terminal_action_gap(self, b: dict[str, torch.Tensor]) -> dict[str, float]:
        """The action-channel probe: decode an all-treat and a never-treat sequence.

        CRN has no latent to hold fixed, so the probe is stated at the level the method
        works at: the difference in decoded terminal risk between the two extreme
        treatment sequences, from the same encoder representation.
        """
        B, T, _ = b["X"].shape
        dev = b["X"].device
        phi0 = self._encode(b)[:, 0]
        early = torch.zeros(B, T, device=dev)
        early[:, 0] = 1.0
        never = torch.zeros(B, T, device=dev)
        _, y1, _ = self._rollout(phi0, early, T)
        _, y0, _ = self._rollout(phi0, never, T)
        last = b["LAST"]
        n_last = float(last.sum().clamp_min(1.0))
        gap = float(((torch.sigmoid(y1) - torch.sigmoid(y0)) * last).sum() / n_last)
        return {"terminal_action_gap": gap, "terminal_worked_gap": 0.0,
                "terminal_total_gap": gap}


def fit_crn(long: pd.DataFrame, static: pd.DataFrame, obs_cols: list[str],
            static_cols: list[str], n_results: int, horizon: int, *,
            epochs: int = 200, patience: int = 20, lr: float = 3e-4, batch_size: int = 64,
            val_frac: float = 0.15, hidden: int = 128, deter: int = 64,
            grl_lambda: float = 1.0, imagine_samples: int = 64, data_seed: int = 0,
            model_seed: int = 0) -> BaselineResult:
    """Fit CRN under the same protocol as the world model and G-Net."""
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

    model = CRN(len(obs_cols), n_results, len(static_cols), hidden=hidden, deter=deter)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    order_rng = np.random.default_rng(model_seed)
    n_train = btr["X"].shape[0]
    hist: list[dict[str, float]] = []
    best, best_state, bad = float("inf"), None, 0
    adv_acc = float("nan")

    for epoch in range(epochs):
        model.train()
        perm = order_rng.permutation(n_train)
        tot, nb, acc = 0.0, 0, 0.0
        for i in range(0, n_train, batch_size):
            idx = torch.from_numpy(perm[i : i + batch_size])
            loss, st = model.loss({k: v[idx] for k, v in btr.items()}, grl_lambda)
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            opt.step()
            tot += float(loss.detach())
            acc += st["adv_treat_acc"]
            nb += 1
        model.eval()
        with torch.no_grad():
            val_loss, _ = model.loss(bva, grl_lambda)
        adv_acc = acc / max(nb, 1)
        hist.append({"epoch": epoch, "train_loss": tot / max(nb, 1),
                     "val_loss": float(val_loss), "adv_treat_acc": adv_acc})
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
        "adv_treat_acc_final": adv_acc,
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
    return BaselineResult("B5_crn", model, norm, hist, diagnostics)


def crn_contrasts(model: CRN, batch: dict[str, torch.Tensor], eps: float = 0.05,
                  n_samples: int = 256, seed: int = 0) -> dict[str, float]:
    """The two estimands under CRN, through the shared definition in `common`."""
    return contrasts_for(model, batch, eps=eps, n_samples=n_samples, seed=seed)
