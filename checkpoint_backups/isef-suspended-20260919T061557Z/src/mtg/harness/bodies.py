"""Trial bodies: the callables the runner executes.

A body is a pure function of `(trial, config, seeds, logger)`. It never loops over
seeds, never reads the registry, and never decides where to write -- the harness owns
all three. That is what makes a trial reproducible in isolation.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from mtg.config.schema import Config
from mtg.contracts import validate_pair
from mtg.eval.compare import ESTIMAND, run_all
from mtg.harness.runner import TrialResult
from mtg.harness.trial import Trial
from mtg.utils.logging import RunLogger
from mtg.utils.seeding import stream_seed

_STATIC_COLS = ["age", "heme"]



def _cell_truth_seed(trial: Trial, master_seed: int) -> int:
    """A ground-truth seed shared by every trial in the same simulation cell.

    Truth is a property of the cell (assignment, gamma, config), not of a trial. Drawing
    it per trial makes the truth wobble by its own Monte Carlo error -- measured at
    0.03-0.05 pp at n_truth = 200,000 -- which then leaks into the between-seed spread and
    into every paired contrast, where it enters twice. Deriving it from the cell makes the
    truth identical across seeds, so a paired difference of biases is exactly a paired
    difference of estimates.
    """
    cell = f"truth|{trial.config_digest}|{trial.gamma_or_real}|{trial.split}"
    return stream_seed(master_seed, cell, "eval")


def simulation_benchmark(trial: Trial, cfg: Config, seeds: dict[str, int], logger: RunLogger) -> TrialResult:
    """One simulated cohort, every registered estimator, scored against known truth.

    The simulator supplies truth for both the deterministic and the softened versions
    of each policy. Parts A and B evaluate deterministic policies; the Part C off-policy
    estimators evaluate softened ones. Each estimator is scored against the version it
    actually evaluated, so a bias number is never inflated by a policy mismatch.
    """
    from mtg.sim.pomdp_sim import OBS, SimConfig, TrueBehavior, ground_truth, simulate

    randomized = trial.gamma_or_real == "randomized"
    gamma = 0.0 if randomized else float(trial.gamma_or_real or 0.0)
    n = int(trial.n or 1900)

    sim_cfg = SimConfig(n=n, gamma=gamma, randomized=randomized)
    behavior = TrueBehavior(sim_cfg)
    static, long = simulate(sim_cfg, behavior, seed=seeds["data"])
    validate_pair(static, long)
    logger.info("cohort_built", n_stays=len(static), n_rows=len(long),
                event_rate=float(static["y"].mean()), a0_rate=float(static["a0"].mean()))

    truth = ground_truth(sim_cfg, seed=_cell_truth_seed(trial, cfg.seed),
                         n_truth=cfg.sim_benchmark.n_truth, eps=cfg.partC.eps)
    part_cfg: dict[str, Any] = {
        "eps": cfg.partC.eps,
        "K": cfg.partC.K,
        "grace_blocks": cfg.cohort.grace_blocks,
        "min_ess_fraction": cfg.partC.min_ess_fraction,
        "min_rows_per_action": cfg.partC.min_rows_per_action,
        "behavior_check_tolerance": cfg.partC.behavior_check_tolerance,
    }
    result = run_all(static, long, list(OBS), _STATIC_COLS, part_cfg,
                     seed=seeds["data"], model_seed=seeds["model"])

    rows = []
    for name, point in result["estimates"].items():
        estimand = ESTIMAND[name]
        target = _truth_for(truth, name, estimand)
        rows.append({
            "estimator": name,
            "estimand": estimand,
            "point": float(point),
            "truth": target,
            "error": float(point) - target,
            "sign_error": bool(np.sign(point) != np.sign(target)),
            "policy_version": "soft" if name.startswith("C") else "det",
        })
    estimates = pd.DataFrame(rows)

    flags = list(result["diagnostics"].get("C0_flags", [])) + list(result["diagnostics"].get("C1_flags", []))
    metrics: dict[str, Any] = {
        "n_stays": len(static),
        "event_rate": float(static["y"].mean()),
        "mean_abs_error": float(estimates["error"].abs().mean()),
        "n_sign_errors": int(estimates["sign_error"].sum()),
        "n_flags": len(flags),
        "belief_bic": float(result["diagnostics"].get("belief_bic", float("nan"))),
    }
    for _, r in estimates.iterrows():
        metrics[f"rd__{r['estimator']}"] = r["point"]
        metrics[f"err__{r['estimator']}"] = r["error"]

    diagnostics = {k: v for k, v in result["diagnostics"].items()}
    diagnostics["truth"] = truth
    diagnostics["flags"] = flags
    return TrialResult(metrics=metrics, estimates=estimates, diagnostics=diagnostics)


def _truth_for(truth: dict[str, Any], estimator: str, estimand: str) -> float:
    """Pick the ground-truth value matching the policy version an estimator evaluated.

    Part C softens its evaluation policies, so it is scored against `soft`; Parts A and
    B evaluate deterministic policies and are scored against `det`.
    """
    version = "soft" if estimator.startswith("C") else "det"
    key = "E1_RD_early_vs_usual" if estimand == "E1" else "E2_RD_early_vs_never"
    return float(truth[version][key])


BODIES = {
    "EXP-01": simulation_benchmark,
    "EXP-02": simulation_benchmark,
    "EXP-03": simulation_benchmark,
    "EXP-04": simulation_benchmark,
    "EXP-09": simulation_benchmark,
    "EXP-23": simulation_benchmark,
}


_WM_VARIANTS: dict[str, dict[str, object]] = {
    "B2_recon": {},
    "B3_nolatent": {"latent_etiology": False},
    "bet1_jepa": {"bet1_jepa": True},
    "bet2_anchor": {"bet2_anchor": True},
    "bet3_voi": {"bet3_voi": True},
    "bet4_balance": {"bet4_balance": True},
    "bet1_no_vicreg": {"bet1_jepa": True, "vicreg_var_weight": 0.0, "vicreg_cov_weight": 0.0},
    "bet2_no_anchor": {"bet2_anchor": True, "anchor_weight": 0.0},
    "all_bets": {"bet1_jepa": True, "bet2_anchor": True, "bet3_voi": True, "bet4_balance": True},
    # -- beyond JEPA. Each new bet ships with the ablation that isolates its mechanism
    # from the parameters it adds, because a head with weight zero still changes the
    # optimiser's step and a bet that wins only by being bigger has not won.
    "bet5_ensemble": {"bet5_ensemble": True},
    "bet6_decision": {"bet6_decision": True},
    "bet6_no_openloop": {"bet6_decision": True, "decision_weight": 0.0},
    # Exploratory, added after one development-seed run: hold the total outcome weight
    # fixed instead of adding a second copy of it.
    "bet6_balanced": {"bet6_decision": True, "decision_weight": 0.5,
                      "decision_teacher_weight": 0.5},
    "bet6_pure": {"bet6_decision": True, "decision_weight": 1.0,
                  "decision_teacher_weight": 0.0},
    "bet7_light": {"bet7_bisim": True, "bisim_weight": 0.1, "value_weight": 0.5},
    # Mechanism test for bet 6, not a tuning ladder: does warming the rollout's leading
    # blocks restore the policy contrast monotonically?
    "bet6_warm1": {"bet6_decision": True, "decision_warm_blocks": 1},
    "bet6_warm2": {"bet6_decision": True, "decision_warm_blocks": 2},
    "bet7_bisim": {"bet7_bisim": True},
    "bet7_no_metric": {"bet7_bisim": True, "bisim_weight": 0.0},
    # The causal-admissibility contrast: which block's filtered belief conditions the
    # rollout. `belief0` uses q(e | o_0), the only choice that does not condition a
    # counterfactual starting at block 0 on observations from later blocks.
    "belief0": {"belief_block": 0},
    "bet6_belief0": {"bet6_decision": True, "belief_block": 0},
    "jepa+decision": {"bet1_jepa": True, "bet6_decision": True},
    "all_bets_v2": {"bet1_jepa": True, "bet2_anchor": True, "bet3_voi": True,
                    "bet4_balance": True, "bet6_decision": True, "bet7_bisim": True,
                    "belief_block": 0},
}

_BASELINE_VARIANTS = ("B4_gnet", "B5_crn")


def world_model(trial: Trial, cfg: Config, seeds: dict[str, int], logger: RunLogger) -> TrialResult:
    """Train one world-model variant on one simulated cohort and score it against truth.

    The data seed draws the patients; the model seed drives initialisation and minibatch
    order. They are separate streams so EXP-23 can attribute between-run spread to the
    patient draw or to model fitting.

    Every mandatory diagnostic is recorded, and a variant whose behavior check fails is
    reported with its numbers rather than dropped -- a model-based estimate from an
    uncalibrated model is exactly the thing the analysis plan says must not be quietly
    averaged in.
    """
    from mtg.partC.rssm import to_tensors
    from mtg.partC.world import (
        WorldModelConfig,
        action_probe,
        etiology_alignment,
        model_based_contrasts,
        train_world_model,
    )
    from mtg.sim.pomdp_sim import OBS, SimConfig, TrueBehavior, ground_truth, simulate

    randomized = trial.gamma_or_real == "randomized"
    gamma = 0.0 if randomized else float(trial.gamma_or_real or 0.0)
    n = int(trial.n or 1900)
    # Learning-curve variants carry their fraction in the name ("B2_recon@25").
    base_variant = trial.variant.split("@")[0]
    overrides = dict(_WM_VARIANTS[base_variant])
    fraction = (float(trial.variant.split("@")[1]) / 100.0 if "@" in trial.variant
                else float(trial.params.get("train_fraction", 1.0)))

    base = cfg.partC.rssm.model_dump()
    base.pop("latent_etiology", None)
    wm_cfg = WorldModelConfig(
        **{k: v for k, v in base.items() if k in WorldModelConfig.__dataclass_fields__},
        train_fraction=fraction,
        **overrides,  # type: ignore[arg-type]
    )

    sim_cfg = SimConfig(n=n, gamma=gamma, randomized=randomized)
    static, long = simulate(sim_cfg, TrueBehavior(sim_cfg), seed=seeds["data"])
    validate_pair(static, long)
    logger.info("cohort_built", n_stays=len(static), variant=trial.variant,
                train_fraction=fraction)

    result = train_world_model(long, static, list(OBS), _STATIC_COLS, 4,
                               cfg.cohort.horizon_blocks, wm_cfg,
                               data_seed=seeds["data"], model_seed=seeds["model"])
    for key, value in result.diagnostics.items():
        if isinstance(value, bool) and not value and key.startswith(("behavior_check", "val_loss")):
            logger.flag(f"wm_{key}", variant=trial.variant)

    truth = ground_truth(sim_cfg, seed=_cell_truth_seed(trial, cfg.seed),
                         n_truth=cfg.sim_benchmark.n_truth, eps=cfg.partC.eps)
    batch, _ = to_tensors(long, static, list(OBS), _STATIC_COLS, 4,
                          cfg.cohort.horizon_blocks, result.norm)
    contrasts = model_based_contrasts(result.model, batch, eps=cfg.partC.eps,
                                      n_samples=wm_cfg.imagine_samples,
                                      seed=seeds["eval"] % (2**31))
    align = (etiology_alignment(result.model, batch, static["E"].to_numpy())
             if "E" in static.columns and wm_cfg.latent_etiology
             else {"matched_accuracy": float("nan"), "chance": float("nan")})
    probe = action_probe(result.model, batch, seed=seeds["model"])
    spread = (result.model.imagine_risk_spread(
        batch, "early", eps=cfg.partC.eps, n_samples=wm_cfg.imagine_samples,
        seed=seeds["eval"] % (2**31))
        if wm_cfg.bet5_ensemble else {"sd": float("nan")})

    rows = []
    for estimand, key in (("E1", "E1_rd"), ("E2", "E2_rd")):
        target = float(truth["soft"][
            "E1_RD_early_vs_usual" if estimand == "E1" else "E2_RD_early_vs_never"])
        point = float(contrasts[key])
        rows.append({
            "estimator": f"WM_{trial.variant}_{estimand}",
            "estimand": estimand,
            "point": point,
            "truth": target,
            "error": point - target,
            "sign_error": bool(np.sign(point) != np.sign(target)),
            "policy_version": "soft",
        })
    estimates = pd.DataFrame(rows)

    metrics: dict[str, Any] = {
        "variant": trial.variant,
        "train_fraction": fraction,
        "E1_rd": contrasts["E1_rd"],
        "E2_rd": contrasts["E2_rd"],
        "E1_err": rows[0]["error"],
        "E2_err": rows[1]["error"],
        "matched_accuracy": align["matched_accuracy"],
        "action_probe_auroc": probe["action_probe_auroc"],
        "trustworthy": result.trustworthy,
        # How much of the simulator's true policy spread the imagined rollout reproduces.
        # This is the number that exposed the attenuation defect, and nothing else did:
        # every other diagnostic passed while it sat at 0.17.
        "contrast_recovery": _contrast_recovery(contrasts, truth),
        "ensemble_risk_sd": spread.get("sd", float("nan")),
        **{k: v for k, v in result.diagnostics.items() if isinstance(v, (int, float, bool, str))},
    }
    diagnostics = {
        "training_history": result.history.to_dict(orient="list"),
        "world_model": result.diagnostics,
        "contrasts": contrasts,
        "alignment": align,
        "action_probe": probe,
        "ensemble_spread": spread,
        "truth": truth,
        "config": wm_cfg.to_dict(),
    }
    return TrialResult(metrics=metrics, estimates=estimates, diagnostics=diagnostics)


def _contrast_recovery(contrasts: dict[str, float], truth: dict[str, Any]) -> float:
    """Imagined policy spread as a fraction of the simulator's true policy spread.

    Spread, not bias: a model can sit close to the truth on one contrast and still have
    collapsed the whole policy family onto a point, and the bias on a single estimand will
    not show it. The ratio uses `risk_early - risk_never`, the widest separation the
    policy family contains, against the same quantity under truth.

    Only defined in simulation, where truth exists. The real-data stand-in is
    `terminal_total_gap`, which needs no ground truth and is reported everywhere.
    """
    true_span = abs(float(truth["soft"]["E2_RD_early_vs_never"]))
    if true_span < 1e-9:
        return float("nan")
    return float(abs(contrasts["risk_early"] - contrasts["risk_never"]) / true_span)


def baseline_model(trial: Trial, cfg: Config, seeds: dict[str, int],
                   logger: RunLogger) -> TrialResult:
    """Fit one published-method baseline on one simulated cohort and score it against truth.

    Shares the trial contract, the seed streams, the cohort, the ground-truth seed and the
    estimand definitions with `world_model`, so a bias difference between a baseline and
    the proposed method is a difference between the methods. The only thing that varies is
    which model is fitted.
    """
    from mtg.baselines import contrasts_for, fit_crn, fit_gnet
    from mtg.partC.rssm import to_tensors
    from mtg.sim.pomdp_sim import OBS, SimConfig, TrueBehavior, ground_truth, simulate

    randomized = trial.gamma_or_real == "randomized"
    gamma = 0.0 if randomized else float(trial.gamma_or_real or 0.0)
    n = int(trial.n or 1900)
    rssm = cfg.partC.rssm.model_dump()
    common = {
        "epochs": int(rssm.get("epochs", 200)),
        "patience": int(rssm.get("patience", 20)),
        "lr": float(rssm.get("lr", 3e-4)),
        "batch_size": int(rssm.get("batch_size", 64)),
        "val_frac": float(rssm.get("val_frac", 0.15)),
        "hidden": int(rssm.get("hidden", 128)),
        "deter": int(rssm.get("deter_dim", 64)),
        "imagine_samples": int(rssm.get("imagine_samples", 256)),
        "data_seed": seeds["data"],
        "model_seed": seeds["model"],
    }

    sim_cfg = SimConfig(n=n, gamma=gamma, randomized=randomized)
    static, long = simulate(sim_cfg, TrueBehavior(sim_cfg), seed=seeds["data"])
    validate_pair(static, long)
    logger.info("cohort_built", n_stays=len(static), variant=trial.variant)

    fitters = {"B4_gnet": fit_gnet, "B5_crn": fit_crn}
    if trial.variant not in fitters:
        raise KeyError(f"unknown baseline variant {trial.variant!r}")
    result = fitters[trial.variant](long, static, list(OBS), _STATIC_COLS, 4,
                                    cfg.cohort.horizon_blocks, **common)  # type: ignore[arg-type]

    for key in ("behavior_check_within_2pp", "val_loss_decreased", "action_channel_open"):
        if not result.diagnostics.get(key):
            logger.flag(f"baseline_{key}_failed", variant=trial.variant)

    truth = ground_truth(sim_cfg, seed=_cell_truth_seed(trial, cfg.seed),
                         n_truth=cfg.sim_benchmark.n_truth, eps=cfg.partC.eps)
    batch, _ = to_tensors(long, static, list(OBS), _STATIC_COLS, 4,
                          cfg.cohort.horizon_blocks, result.norm)
    contrasts = contrasts_for(result.model, batch, eps=cfg.partC.eps,  # type: ignore[arg-type]
                              n_samples=int(rssm.get("imagine_samples", 256)),
                              seed=seeds["eval"] % (2**31))

    rows = []
    for estimand, key in (("E1", "E1_rd"), ("E2", "E2_rd")):
        target = float(truth["soft"][
            "E1_RD_early_vs_usual" if estimand == "E1" else "E2_RD_early_vs_never"])
        point = float(contrasts[key])
        rows.append({
            "estimator": f"WM_{trial.variant}_{estimand}",
            "estimand": estimand,
            "point": point,
            "truth": target,
            "error": point - target,
            "sign_error": bool(np.sign(point) != np.sign(target)),
            "policy_version": "soft",
        })
    estimates = pd.DataFrame(rows)

    metrics: dict[str, Any] = {
        "variant": trial.variant,
        "train_fraction": 1.0,
        "E1_rd": contrasts["E1_rd"],
        "E2_rd": contrasts["E2_rd"],
        "E1_err": rows[0]["error"],
        "E2_err": rows[1]["error"],
        "matched_accuracy": float("nan"),
        "action_probe_auroc": float("nan"),
        "trustworthy": result.trustworthy,
        "contrast_recovery": _contrast_recovery(contrasts, truth),
        "ensemble_risk_sd": float("nan"),
        **{k: v for k, v in result.diagnostics.items() if isinstance(v, (int, float, bool, str))},
    }
    diagnostics = {
        "training_history": result.history,
        "world_model": result.diagnostics,
        "contrasts": contrasts,
        "truth": truth,
        "config": common,
    }
    return TrialResult(metrics=metrics, estimates=estimates, diagnostics=diagnostics)


def world_model_dr(trial: Trial, cfg: Config, seeds: dict[str, int],
                   logger: RunLogger) -> TrialResult:
    """Every estimator for the same cohort, including the doubly robust ones.

    The point of this experiment is that the world model stops being a number reported
    beside WIS and FQE with a warning attached, and becomes a control variate inside an
    estimator that is consistent if *either* it or the behavior model is right. Five
    families are scored against the same truth, on the same cohort, under the same seeds:

        WIS          importance weighting alone -- unbiased, high variance
        FQE          fitted Q evaluation -- a regression, no weights
        model        the imagined rollout alone -- not an identification strategy
        WDR          Jiang & Li's doubly robust estimator, self-normalised
        MAGIC        Thomas & Brunskill's blend across the partial-horizon ladder

    A world model that loses to WIS on its own can still earn its place here, and that is
    the claim the experiment is built to test rather than assert.
    """
    from mtg.eval.compare import add_state
    from mtg.ope import doubly_robust, eval_policy_p1, magic, run_ope, to_block_arrays
    from mtg.partC.rssm import to_tensors
    from mtg.partC.world import WorldModelConfig, train_world_model
    from mtg.sim.pomdp_sim import OBS, SimConfig, TrueBehavior, ground_truth, simulate

    randomized = trial.gamma_or_real == "randomized"
    gamma = 0.0 if randomized else float(trial.gamma_or_real or 0.0)
    n = int(trial.n or 1900)
    horizon = cfg.cohort.horizon_blocks
    overrides = dict(_WM_VARIANTS[trial.variant.split("@")[0]])
    base = cfg.partC.rssm.model_dump()
    base.pop("latent_etiology", None)
    wm_cfg = WorldModelConfig(
        **{k: v for k, v in base.items() if k in WorldModelConfig.__dataclass_fields__},
        **overrides,  # type: ignore[arg-type]
    )

    sim_cfg = SimConfig(n=n, gamma=gamma, randomized=randomized)
    static, long = simulate(sim_cfg, TrueBehavior(sim_cfg), seed=seeds["data"])
    validate_pair(static, long)
    long, state_cols = add_state(long, static, list(OBS), _STATIC_COLS)
    logger.info("cohort_built", n_stays=len(static), variant=trial.variant)

    part_cfg: dict[str, Any] = {
        "eps": cfg.partC.eps, "K": cfg.partC.K,
        "min_ess_fraction": cfg.partC.min_ess_fraction,
        "min_rows_per_action": cfg.partC.min_rows_per_action,
        "behavior_check_tolerance": cfg.partC.behavior_check_tolerance,
    }
    ope = run_ope(long, static, state_cols, cfg.partC.eps, seed=seeds["model"],
                  min_ess_fraction=part_cfg["min_ess_fraction"],
                  min_rows_per_action=part_cfg["min_rows_per_action"],
                  behavior_tolerance=part_cfg["behavior_check_tolerance"], logger=logger)
    pi_b1 = np.nan_to_num(np.asarray(ope["pi_b1"], dtype=float), nan=0.5)

    result = train_world_model(long, static, list(OBS), _STATIC_COLS, 4, horizon, wm_cfg,
                               data_seed=seeds["data"], model_seed=seeds["model"])
    batch, _ = to_tensors(long, static, list(OBS), _STATIC_COLS, 4, horizon, result.norm)

    blocks = to_block_arrays(long, static, horizon, {
        "a": long["a"].to_numpy(),
        "at_risk": long["at_risk"].to_numpy(),
        "valid": np.ones(len(long)),
        "pi_b": pi_b1,
    })
    y = static["y"].to_numpy(float)
    eval_seed = seeds["eval"] % (2**31)

    risks: dict[str, dict[str, float]] = {k: {} for k in ("model", "wdr", "magic")}
    diag_extra: dict[str, Any] = {}
    for policy in ("early", "never", "delay_usual"):
        pi_e = to_block_arrays(long, static, horizon, {
            "p": eval_policy_p1(policy, long, cfg.partC.eps, pi_b1=pi_b1)})["p"]
        v_hat, q_hat = result.model.imagined_values(
            batch, policy, eps=cfg.partC.eps,
            n_samples=max(wm_cfg.imagine_samples // 8, 8), seed=eval_seed)
        v_np, q_np = v_hat.cpu().numpy(), q_hat.cpu().numpy()
        risks["model"][policy] = float(1.0 - v_np[:, 0].mean())
        wdr = doubly_robust(y, blocks["a"], blocks["pi_b"], pi_e, blocks["at_risk"],
                            blocks["valid"], v_np, q_np, clip=cfg.partC.is_clip)
        mg = magic(y, blocks["a"], blocks["pi_b"], pi_e, blocks["at_risk"],
                   blocks["valid"], v_np, q_np, clip=cfg.partC.is_clip, seed=eval_seed)
        risks["wdr"][policy] = wdr["risk"]
        risks["magic"][policy] = mg["risk"]
        diag_extra[f"wdr_{policy}"] = {k: v for k, v in wdr.items() if k != "per_stay"}
        diag_extra[f"magic_{policy}"] = mg

    truth = ground_truth(sim_cfg, seed=_cell_truth_seed(trial, cfg.seed),
                         n_truth=cfg.sim_benchmark.n_truth, eps=cfg.partC.eps)
    t1 = float(truth["soft"]["E1_RD_early_vs_usual"])
    t2 = float(truth["soft"]["E2_RD_early_vs_never"])

    rows = []
    for family, r in risks.items():
        for estimand, target, point in (
            ("E1", t1, r["early"] - r["delay_usual"]),
            ("E2", t2, r["early"] - r["never"]),
        ):
            rows.append({"estimator": f"{family}_{estimand}", "estimand": estimand,
                         "point": float(point), "truth": target,
                         "error": float(point) - target,
                         "sign_error": bool(np.sign(point) != np.sign(target)),
                         "policy_version": "soft"})
    # `run_ope` reports its contrasts directly rather than through the ESTIMAND map,
    # which is keyed on the Part C estimator names used by EXP-01.
    for est in ("wis", "fqe"):
        for estimand, target in (("E1", t1), ("E2", t2)):
            point = float(ope[f"{estimand}_rd_{est}"])
            rows.append({"estimator": f"{est}_{estimand}", "estimand": estimand,
                         "point": point, "truth": target, "error": point - target,
                         "sign_error": bool(np.sign(point) != np.sign(target)),
                         "policy_version": "soft"})
    estimates = pd.DataFrame(rows)

    metrics: dict[str, Any] = {
        "variant": trial.variant,
        "trustworthy": result.trustworthy,
        "mean_abs_error": float(estimates["error"].abs().mean()),
        **{f"err__{r['estimator']}": r["error"] for r in rows},
        **{k: v for k, v in result.diagnostics.items() if isinstance(v, (int, float, bool, str))},
    }
    diagnostics = {
        "world_model": result.diagnostics,
        "ope": ope["diagnostics"],
        "dr": diag_extra,
        "truth": truth,
        "config": wm_cfg.to_dict(),
    }
    return TrialResult(metrics=metrics, estimates=estimates, diagnostics=diagnostics)


BODIES["EXP-26"] = world_model_dr
BODIES.update({e: world_model for e in
               ("EXP-11", "EXP-12", "EXP-13", "EXP-14", "EXP-15", "EXP-16", "EXP-17", "EXP-19",
                "EXP-20", "EXP-21", "EXP-22", "EXP-24", "EXP-25")})
BODIES["EXP-18"] = baseline_model
