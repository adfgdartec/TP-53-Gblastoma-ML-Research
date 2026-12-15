"""The experiment registry: which trials exist, for every experiment in the protocol.

Each builder is a pure function from config to a list of trials, so the set of trials
in a sweep is reproducible from the config digest alone and a sweep can be enumerated
without running anything.
"""
from __future__ import annotations

from collections.abc import Callable

from mtg.config.schema import Config
from mtg.harness.trial import Trial

Builder = Callable[[Config, str], list[Trial]]
_REGISTRY: dict[str, Builder] = {}


def register(experiment_id: str) -> Callable[[Builder], Builder]:
    def deco(fn: Builder) -> Builder:
        _REGISTRY[experiment_id] = fn
        return fn

    return deco


def build(experiment_id: str, cfg: Config, digest: str) -> list[Trial]:
    """All trials for one experiment.

    Raises:
        KeyError: if the experiment is not registered, rather than returning an empty
            sweep that would look like a completed one.
    """
    if experiment_id not in _REGISTRY:
        raise KeyError(f"unknown experiment {experiment_id!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[experiment_id](cfg, digest)


def known() -> list[str]:
    return sorted(_REGISTRY)


@register("EXP-01")
def _exp01(cfg: Config, digest: str) -> list[Trial]:
    """Simulation benchmark: every estimator across assignment x gamma x n x seed.

    The grid is 5 assignment-gamma settings (one randomized arm plus one per gamma)
    times len(ns) sample sizes times `seeds` seeds. Each trial runs every registered
    estimator, so the estimator axis is inside a trial rather than across trials --
    that is what makes the paired bootstrap and the paired bias comparison possible.
    """
    settings: list[float | str] = ["randomized"] if cfg.sim_benchmark.include_randomized else []
    settings += list(cfg.sim_benchmark.gammas)
    return [
        Trial(
            experiment_id="EXP-01",
            variant="all_estimators",
            config_digest=digest,
            seed=seed,
            split="sim",
            n=n,
            gamma_or_real=setting,
        )
        for setting in settings
        for n in cfg.sim_benchmark.ns
        for seed in range(cfg.sim_benchmark.seeds)
    ]


@register("EXP-02")
def _exp02(cfg: Config, digest: str) -> list[Trial]:
    """Interval coverage of every estimator under randomization."""
    return [
        Trial("EXP-02", "coverage", digest, seed, "sim", n, "randomized")
        for n in cfg.sim_benchmark.ns
        for seed in range(cfg.sim_benchmark.seeds)
    ]


@register("EXP-03")
def _exp03(cfg: Config, digest: str) -> list[Trial]:
    """Weight-truncation sensitivity: none, 0.99, 0.95."""
    return [
        Trial("EXP-03", f"trunc_{q}", digest, seed, "sim", 1900, 0.0)
        for q in ("none", "0.99", "0.95")
        for seed in range(cfg.sim_benchmark.seeds)
    ]


@register("EXP-04")
def _exp04(cfg: Config, digest: str) -> list[Trial]:
    """Softening sensitivity: eps in {0.02, 0.05, 0.10}."""
    return [
        Trial("EXP-04", f"eps_{e}", digest, seed, "sim", 1900, 0.0, params={"eps": e})
        for e in (0.02, 0.05, 0.10)
        for seed in range(cfg.sim_benchmark.seeds)
    ]


@register("EXP-09")
def _exp09(cfg: Config, digest: str) -> list[Trial]:
    """Belief model order selection, K = 2..6."""
    return [
        Trial("EXP-09", f"K{k}", digest, seed, "sim", 1900, 0.0, params={"K": k})
        for k in range(2, 7)
        for seed in range(cfg.sim_benchmark.seeds)
    ]


@register("EXP-23")
def _exp23(cfg: Config, digest: str) -> list[Trial]:
    """Variance decomposition: data_seed and model_seed varied independently.

    A factorial subgrid rather than the diagonal, because the whole point is to
    separate between-seed variance attributable to the patient draw from variance
    attributable to model fitting. Varying both together, as a single `seed` argument
    does, makes the two indistinguishable.
    """
    # audit: unused-ok -- `cfg` is fixed by the Builder protocol
    return [
        Trial(
            "EXP-23",
            f"d{data_seed}_m{model_seed}",
            digest,
            data_seed,
            "sim",
            1900,
            0.0,
            repeat_index=model_seed,
            params={"data_seed": data_seed, "model_seed": model_seed},
        )
        for data_seed in range(5)
        for model_seed in range(5)
    ]


_WM_GRID: dict[str, tuple[str, ...]] = {
    "EXP-11": ("B2_recon",),
    "EXP-12": ("B2_recon", "B3_nolatent"),
    "EXP-13": ("B2_recon", "bet1_jepa", "bet1_no_vicreg"),
    "EXP-14": ("B2_recon", "bet2_anchor", "bet2_no_anchor"),
    "EXP-15": ("B2_recon", "bet3_voi"),
    "EXP-16": ("B2_recon", "bet4_balance"),
    "EXP-17": ("B2_recon", "all_bets"),
    # -- beyond JEPA
    # EXP-20: does training on the path imagination actually walks fix the attenuation
    # that reconstruction and JEPA both left in place? Each arm carries its own
    # mechanism-isolating ablation, so a win cannot be attributed to added parameters.
    "EXP-20": ("B2_recon", "bet6_decision", "bet6_no_openloop", "bet7_bisim",
               "bet7_no_metric", "bet5_ensemble"),
    # Exploratory weight arms, labelled as such. EXP-20 is the pre-registered comparison
    # and is not edited; this is a separate experiment so the two cannot be confused in
    # the registry or in the paper.
    "EXP-24": ("B2_recon", "bet6_balanced", "bet6_pure", "bet7_light"),
    # EXP-25 is a mechanism experiment with a directional prediction, registered before it
    # ran: if the pure open-loop term collapses the contrast because a prior rollout is
    # too uninformative to support using the action, then recovery should rise
    # monotonically from bet6_pure through warm1 to warm2.
    "EXP-25": ("B2_recon", "bet6_pure", "bet6_warm1", "bet6_warm2"),
    # EXP-21: the anticausal leak. `belief0` conditions the rollout on q(e | o_0);
    # B2_recon conditions it on q(e | o_0..o_4), which includes blocks that the
    # counterfactual policy would have changed. The difference is the size of the leak.
    "EXP-21": ("B2_recon", "belief0", "bet6_belief0"),
    # EXP-22: do the two representation bets compose, or do they target the same variance?
    "EXP-22": ("B2_recon", "jepa+decision", "all_bets_v2"),
}

# Published methods, not ablations of our own model. Run through `baseline_model`, which
# shares the cohort, seeds, truth seed and estimand definitions with the world model.
_BASELINE_GRID: dict[str, tuple[str, ...]] = {
    "EXP-18": ("B4_gnet", "B5_crn"),
}

# EXP-26 scores every estimator family on one cohort: WIS, FQE, the imagined rollout
# alone, the doubly robust estimator that uses the rollout as a control variate, and the
# MAGIC blend across the partial-horizon ladder. Registered prediction: WDR beats both the
# model-based estimate and WIS on |E2 bias|, because it needs only one of the two to be
# right, and MAGIC is no worse than WDR.
_DR_GRID: dict[str, tuple[str, ...]] = {
    "EXP-26": ("B2_recon",),
}


def _world_model_builder(experiment_id: str) -> Builder:
    """Five model seeds crossed with five data seeds, per the repetition minimum.

    The two seed streams are crossed rather than run down the diagonal, so the variance
    decomposition can separate patient-draw variance from model-fitting variance. A
    diagonal gives five points and no way to tell the two apart.
    """

    def build_fn(cfg: Config, digest: str) -> list[Trial]:
        # audit: unused-ok -- `cfg` is fixed by the Builder protocol
        return [
            Trial(experiment_id, variant, digest, seed=data_seed, split="sim", n=1900,
                  gamma_or_real=0.0, repeat_index=model_seed,
                  params={"data_seed": data_seed, "model_seed": model_seed})
            for variant in _WM_GRID[experiment_id]
            for data_seed in range(5)
            for model_seed in range(5)
        ]

    return build_fn


def _world_model_builder_for(grid: dict[str, tuple[str, ...]], experiment_id: str) -> Builder:
    """The same 5 x 5 seed grid, for a grid held in a different table."""

    def build_fn(cfg: Config, digest: str) -> list[Trial]:
        # audit: unused-ok -- `cfg` is fixed by the Builder protocol
        return [
            Trial(experiment_id, variant, digest, seed=data_seed, split="sim", n=1900,
                  gamma_or_real=0.0, repeat_index=model_seed,
                  params={"data_seed": data_seed, "model_seed": model_seed})
            for variant in grid[experiment_id]
            for data_seed in range(5)
            for model_seed in range(5)
        ]

    return build_fn


def _baseline_builder(experiment_id: str) -> Builder:
    """The same 5 x 5 seed grid the world model gets, for the same reason."""

    def build_fn(cfg: Config, digest: str) -> list[Trial]:
        # audit: unused-ok -- `cfg` is fixed by the Builder protocol
        return [
            Trial(experiment_id, variant, digest, seed=data_seed, split="sim", n=1900,
                  gamma_or_real=0.0, repeat_index=model_seed,
                  params={"data_seed": data_seed, "model_seed": model_seed})
            for variant in _BASELINE_GRID[experiment_id]
            for data_seed in range(5)
            for model_seed in range(5)
        ]

    return build_fn


for _exp in _WM_GRID:
    register(_exp)(_world_model_builder(_exp))

for _exp in _BASELINE_GRID:
    register(_exp)(_baseline_builder(_exp))

for _exp in _DR_GRID:
    register(_exp)(_world_model_builder_for(_DR_GRID, _exp))


@register("EXP-19")
def _exp19(cfg: Config, digest: str) -> list[Trial]:
    """Learning curves over 25/50/75/100% of training stays.

    The training fraction is encoded in the *variant*, not only in `params`: `params` is
    deliberately outside the identity hash, so a fraction carried only there would give
    all four curve points the same trial id and three quarters of the sweep would
    overwrite the rest.
    """
    # audit: unused-ok -- `cfg` is fixed by the Builder protocol, not by this builder
    return [
        Trial("EXP-19", f"B2_recon@{int(frac * 100)}", digest, seed=data_seed, split="sim", n=1900,
              gamma_or_real=0.0, repeat_index=model_seed,
              params={"train_fraction": frac, "data_seed": data_seed, "model_seed": model_seed})
        for frac in (0.25, 0.5, 0.75, 1.0)
        for data_seed in range(5)
        for model_seed in range(5)
    ]
