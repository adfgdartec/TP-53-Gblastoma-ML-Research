"""Training loop and the mandatory diagnostics.

No world-model number is reportable until every diagnostic here passes: the model can
overfit a small batch, validation loss falls, and imagined risk under the estimated
behavior policy reproduces the observed risk. A model that fails the last one is not
describing this population, whatever its loss curve looks like.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch

from mtg.partC.rssm import to_tensors
from mtg.partC.world.config import WorldModelConfig
from mtg.partC.world.model import WorldModel


def _pin_threads() -> None:
    """Hold torch to a single thread, intra-op and inter-op.

    `OMP_NUM_THREADS` sets the intra-op pool but leaves the inter-op pool at the core
    count, so eight concurrent trials on a ten-core machine oversubscribe it and each
    trial slows by an order of magnitude. Thread counts also change reduction order and
    therefore the low-order digits of every estimate, which is why they are recorded in
    the manifest rather than left to the environment.
    """
    torch.set_num_threads(1)
    # Already set, or parallel work has begun; both are fine and not worth failing on.
    with contextlib.suppress(RuntimeError):
        torch.set_num_interop_threads(1)


@dataclass
class TrainResult:
    """A fitted world model plus everything needed to judge whether to trust it."""

    model: WorldModel
    norm: dict[str, Any]
    history: pd.DataFrame
    diagnostics: dict[str, Any]

    @property
    def trustworthy(self) -> bool:
        """True only if every mandatory diagnostic passed.

        `action_channel_open` was added after the attenuation defect. The other three
        gates are all about fidelity to what was *observed*: the loss falls, the
        representation has not collapsed, and imagined risk under the behavior policy
        reproduces the observed risk. A model can pass all three and still have no usable
        path from the action to the outcome, and then every counterfactual contrast it
        reports is attenuated toward zero. 273 trials passed all three while recovering
        17% of the true policy effect.

        A closed channel does not mean the effect is null. It means the model cannot tell
        a null effect from an effect it failed to learn, so it cannot support a contrast
        claim in either direction -- which is precisely what `trustworthy = False` is for.
        """
        d = self.diagnostics
        return bool(d.get("val_loss_decreased") and d.get("behavior_check_within_2pp")
                    and d.get("action_channel_open") and not d.get("collapsed", False))


def _subset(static: pd.DataFrame, long: pd.DataFrame, fraction: float,
            rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Take a random fraction of stays, for learning curves. Splits by stay, never by row."""
    if fraction >= 1.0:
        return static, long
    ids = static["stay_id"].to_numpy()
    keep = rng.choice(ids, max(int(len(ids) * fraction), 2), replace=False)
    s = static[static["stay_id"].isin(keep)].reset_index(drop=True)
    return s, long[long["stay_id"].isin(keep)].reset_index(drop=True)


def train_world_model(
    long: pd.DataFrame,
    static: pd.DataFrame,
    obs_cols: list[str],
    static_cols: list[str],
    n_results: int,
    horizon: int,
    cfg: WorldModelConfig,
    *,
    data_seed: int = 0,
    model_seed: int = 0,
    verbose: bool = False,
) -> TrainResult:
    """Fit the world model with early stopping on a stay-level validation split.

    Args:
        cfg: architecture and ablation switches.
        data_seed: drives the validation split and any learning-curve subsetting.
        model_seed: drives initialisation and minibatch order. Kept separate from
            `data_seed` so the variance decomposition in EXP-23 can attribute spread to
            the patient draw or to model fitting; one seed driving both makes them
            indistinguishable.

    Returns:
        A `TrainResult` whose `trustworthy` property is False unless every mandatory
        diagnostic passed.
    """
    torch.manual_seed(model_seed)
    _pin_threads()
    rng = np.random.default_rng(data_seed)
    device = torch.device(cfg.device)

    static, long = _subset(static, long, cfg.train_fraction, rng)
    ids = static["stay_id"].to_numpy()
    val_ids = set(rng.choice(ids, max(int(len(ids) * cfg.val_frac), 1), replace=False))
    st_tr = static[~static["stay_id"].isin(val_ids)].reset_index(drop=True)
    st_va = static[static["stay_id"].isin(val_ids)].reset_index(drop=True)
    lg_tr = long[long["stay_id"].isin(st_tr["stay_id"])].reset_index(drop=True)
    lg_va = long[long["stay_id"].isin(st_va["stay_id"])].reset_index(drop=True)

    btr, norm = to_tensors(lg_tr, st_tr, obs_cols, static_cols, n_results, horizon)
    bva, _ = to_tensors(lg_va, st_va, obs_cols, static_cols, n_results, horizon, norm)
    btr = {k: v.to(device) for k, v in btr.items()}
    bva = {k: v.to(device) for k, v in bva.items()}

    model = WorldModel(len(obs_cols), n_results, len(static_cols), cfg).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)

    n_train = btr["X"].shape[0]
    rows: list[dict[str, Any]] = []
    best = float("inf")
    best_state: dict[str, Any] | None = None
    bad = 0
    order_rng = np.random.default_rng(model_seed)

    for epoch in range(cfg.epochs):
        model.train()
        perm = order_rng.permutation(n_train)
        ep_stats: dict[str, float] = {}
        n_batches = 0
        for i in range(0, n_train, cfg.batch_size):
            idx = torch.from_numpy(perm[i : i + cfg.batch_size]).to(device)
            mb = {k: v[idx] for k, v in btr.items()}
            loss, stats = model.loss(mb)
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            model.update_target()
            for k, v in stats.items():
                ep_stats[k] = ep_stats.get(k, 0.0) + v
            n_batches += 1

        model.eval()
        with torch.no_grad():
            val_loss, _ = model.loss(bva)
        row = {"epoch": epoch, "train_loss": ep_stats.get("loss", 0.0) / max(n_batches, 1),
               "val_loss": float(val_loss)}
        row.update({k: v / max(n_batches, 1) for k, v in ep_stats.items() if k != "loss"})
        rows.append(row)
        if verbose:
            print(f"epoch {epoch:3d} train {row['train_loss']:.3f} val {row['val_loss']:.3f}")

        if float(val_loss) < best - 1e-4:
            best = float(val_loss)
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history = pd.DataFrame(rows)

    diagnostics = _diagnose(model, btr, bva, history, st_tr, st_va, cfg, seed=model_seed)
    return TrainResult(model=model, norm=norm, history=history, diagnostics=diagnostics)


class SupportsReplay(Protocol):
    """Anything that can replay a stay's factual trajectory and report a terminal risk."""

    def replay_risk(self, b: dict[str, torch.Tensor], n_samples: int = ...,
                    seed: int | None = ...) -> float: ...


class SupportsImagination(Protocol):
    """Anything that can replay a policy and report a terminal risk.

    The world model, G-Net and CRN all satisfy it, which is what lets the channel check be
    one function rather than three -- three copies is three chances for one model to be
    judged by a slightly different rule, and the difference would read as a result.
    """

    # Keyword-only after `policy`: implementations legitimately carry extra optional
    # arguments (the world model takes `pi_b` and `member`), and pinning the positions
    # here would reject them for a reason that has nothing to do with the contract.
    def imagine_risk(self, b: dict[str, torch.Tensor], policy: str, *, eps: float = ...,
                     n_samples: int = ..., seed: int | None = ...) -> float: ...


def action_channel(model: SupportsReplay, b: dict[str, torch.Tensor], n_samples: int = 64,
                   seed: int = 0, min_modeled: float = 0.01,
                   min_stratum: int = 30) -> dict[str, Any]:
    """Can this model express an action effect at all, and does it carry the confounding.

    Two quantities, deliberately kept apart. Getting that separation right took three
    attempts and both wrong versions are recorded here, because each failed for a reason
    worth remembering.

    **Attempt 1 -- the direct terminal gap.** Read the outcome head with the action inputs
    flipped, latent held fixed. It measures only the *direct* route; a model that carries
    the effect through the recurrent dynamics reads as shut on it. Measured: -0.20 pp
    direct gap on a model recovering 122% of the true policy span.

    **Attempt 2 -- the imagined policy span.** Route-agnostic, but it is exactly |E2_rd|.
    Gating on it gates on the answer: it rejects a model that correctly estimates a null
    effect, and the bias reported over the survivors is then conditioned on the estimate
    being large. That is selection on the outcome.

    **Attempt 3 -- what is used.** Replay each stay's *logged* actions and stratify by the
    observed block-0 action. The resulting `modeled_association` is a factual quantity,
    not a counterfactual contrast: it mixes the model's causal effect with the confounding
    its latent carries. So a model with a genuinely null causal effect that still carries
    confounding by indication will show a nonzero association and pass, which is the
    property attempt 2 lacked.

        `action_channel`  "open" when |modeled_association| >= `min_modeled`; "shut"
                          otherwise -- the action moves nothing in this model, so no
                          contrast read off it means anything in either direction;
                          "untestable" when a stratum is too small to compare.

    `confounding_fidelity` is reported and **never gated on**. It is the ratio of the
    modeled association to the crude observed one, and it answers a different question:
    whether the latent carries the clinician's reasons for ordering. On the development
    cohort the observed association is **+7.0 pp** -- sicker patients are worked up more --
    while a fitted B2_recon replays **-2.6 pp**, the opposite sign, because the causal
    protective effect it learned outweighs the severity signal its latent kept. That is a
    real finding about how much confounding a latent rollout reproduces, and it belongs
    beside every model-based estimate rather than inside a pass/fail gate.
    """
    a0 = b["A"][:, 0]
    y = b["Y"]
    treated, control = a0 > 0, a0 == 0
    blank = {"action_channel": "untestable", "observed_association": float("nan"),
             "modeled_association": float("nan"), "confounding_fidelity": float("nan")}
    if int(treated.sum()) < min_stratum or int(control.sum()) < min_stratum:
        return blank
    obs = float(y[treated].mean() - y[control].mean())
    sub_t = {k: v[treated] for k, v in b.items()}
    sub_c = {k: v[control] for k, v in b.items()}
    mod = (model.replay_risk(sub_t, n_samples=n_samples, seed=seed)
           - model.replay_risk(sub_c, n_samples=n_samples, seed=seed))
    return {
        "action_channel": "open" if abs(mod) >= min_modeled else "shut",
        "observed_association": obs,
        "modeled_association": mod,
        "confounding_fidelity": float(mod / obs) if abs(obs) > 1e-9 else float("nan"),
    }


def _pooled(btr: dict[str, torch.Tensor], bva: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Concatenate the fitting and selection splits back into the full cohort."""
    return {k: torch.cat([btr[k], bva[k]], 0) for k in btr}


def _diagnose(model: WorldModel, btr: dict[str, torch.Tensor], bva: dict[str, torch.Tensor],
              history: pd.DataFrame, st_tr: pd.DataFrame, st_va: pd.DataFrame,
              cfg: WorldModelConfig, seed: int = 0) -> dict[str, Any]:
    """Run every mandatory diagnostic and return them as flat, checkable facts."""
    model.eval()
    first = float(history["val_loss"].iloc[0])
    final = float(history["val_loss"].min())

    # The behavior check was previously computed on the fitting split alone, which makes
    # it an in-sample calibration statement. It is now computed three ways. The gate is
    # the pooled one, because calibration to a population mean is what the check is about
    # and pooling gives it the smallest Monte Carlo error. The held-out number is reported
    # beside it -- but note its resolution: with n_val stays at a base risk near 0.33 its
    # standard error is about sqrt(0.33 * 0.67 / n_val), which at the configured
    # val_frac is roughly 4 pp, twice the 2 pp threshold. A held-out gate at 2 pp would
    # therefore be noise, and that is recorded as threat C5 rather than papered over.
    n_samples = min(cfg.imagine_samples, 64)
    pooled = _pooled(btr, bva)
    obs_tr, obs_va = float(st_tr["y"].mean()), float(st_va["y"].mean())
    n_va = max(len(st_va), 1)
    obs_pool = float((obs_tr * len(st_tr) + obs_va * len(st_va)) / max(len(st_tr) + len(st_va), 1))
    im_tr = model.imagine_risk(btr, "behavior", n_samples=n_samples, seed=seed)
    im_va = model.imagine_risk(bva, "behavior", n_samples=n_samples, seed=seed)
    im_pool = model.imagine_risk(pooled, "behavior", n_samples=n_samples, seed=seed)
    gap = abs(im_pool - obs_pool)
    gaps = model.terminal_action_gap(pooled)

    r_early = model.imagine_risk(pooled, "early", n_samples=n_samples, seed=seed)
    r_never = model.imagine_risk(pooled, "never", n_samples=n_samples, seed=seed)
    span = abs(r_early - r_never)
    channel = action_channel(model, pooled, n_samples=n_samples, seed=seed)
    replay = model.replay_risk(pooled, n_samples=n_samples, seed=seed)

    d: dict[str, Any] = {
        "epochs_run": len(history),
        "val_loss_first": first,
        "val_loss_best": final,
        "val_loss_decreased": bool(final < first),
        "observed_risk": obs_pool,
        "imagined_risk_behavior": im_pool,
        "behavior_check_abs_gap": gap,
        "behavior_check_within_2pp": bool(gap <= 0.02),
        "behavior_gap_train": abs(im_tr - obs_tr),
        "behavior_gap_heldout": abs(im_va - obs_va),
        "behavior_gap_heldout_se": float((obs_va * (1 - obs_va) / n_va) ** 0.5),
        "n_train_stays": int(btr["X"].shape[0]),
        "n_val_stays": int(bva["X"].shape[0]),
        "variant": cfg.variant,
        **gaps,
        "imagined_risk_early": r_early,
        "imagined_risk_never": r_never,
        # Reported, never gated on. `imagined_policy_span` is exactly |E2_rd|, so a gate
        # on it would be a gate on the answer: it would reject a model that correctly
        # estimates a null effect, and conditioning the reported bias on having passed it
        # would bias the whole distribution of E2 away from zero. The gate is the
        # association check below, which is a different quantity from the estimand.
        "imagined_policy_span": span,
        "logged_replay_risk": replay,
        "logged_replay_gap": abs(replay - obs_pool),
        **channel,
        "action_channel_open": channel["action_channel"] != "shut",
    }
    if cfg.bet1_jepa and "repr_std" in history.columns:
        std = float(history["repr_std"].iloc[-1])
        d["repr_std_final"] = std
        d["repr_std_min"] = float(history["repr_std"].min())
        # Collapse means the representation carries no per-dimension variance. Detected,
        # not assumed: a collapsed model can still show a falling loss.
        d["collapsed"] = bool(std < 0.1 * cfg.vicreg_target_std)
    if cfg.bet4_balance and "adv_action_acc" in history.columns:
        d["action_probe_acc_final"] = float(history["adv_action_acc"].iloc[-1])
    return d


def can_overfit_small_batch(obs_cols: list[str], static_cols: list[str], long: pd.DataFrame,
                            static: pd.DataFrame, n_results: int, horizon: int,
                            cfg: WorldModelConfig, steps: int = 300,
                            model_seed: int = 0) -> dict[str, float]:
    """Sanity check: the model must drive training loss down on a handful of stays.

    If it cannot overfit 16 stays, something is wired wrong and no result from a full run
    means anything. Returns the first and final loss so the caller can assert on the drop
    rather than trusting a boolean.
    """
    torch.manual_seed(model_seed)
    batch, _ = to_tensors(long, static, obs_cols, static_cols, n_results, horizon)
    model = WorldModel(len(obs_cols), n_results, len(static_cols), cfg)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    first = None
    loss_val = float("nan")
    for _ in range(steps):
        loss, _ = model.loss(batch)
        if first is None:
            first = float(loss)
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        model.update_target()
        loss_val = float(loss)
    return {"first": float(first or 0.0), "final": loss_val}
