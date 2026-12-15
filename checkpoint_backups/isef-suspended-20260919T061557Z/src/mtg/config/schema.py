"""Validated configuration.

Layered YAML loaded into a pydantic model that checks types, ranges and cross-field
constraints before any data is touched. An invalid config fails at load, not three
hours into a sweep.

The digest rule: `config_digest = sha256(resolved_config_yaml + itemids_yaml)`. It is
what `configs/LOCK` seals, and what every manifest and registry row records.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class _Strict(BaseModel):
    """Reject unknown keys, so a typo in a YAML key is an error rather than a silently
    ignored setting that leaves the default in place."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Strict):
    mimic_root: str
    note_root: str
    parquet_root: str = ""
    work_dir: str
    itemid_map: str


class CohortConfig(_Strict):
    min_age: int = Field(ge=0, le=120)
    t0_definition: str
    first_eligible_stay_only: bool = True
    exclude_dementia: bool = True
    exclude_comfort_care_before_t0: bool = True
    block_hours: int = Field(gt=0, le=72)
    horizon_blocks: int = Field(gt=0, le=60)
    grace_blocks: int = Field(ge=0, le=60)
    outcome_days: int = Field(gt=0)
    primary_outcome: str
    workup_tier: int = Field(ge=1, le=3)

    @model_validator(mode="after")
    def _grace_within_horizon(self) -> CohortConfig:
        if self.grace_blocks > self.horizon_blocks:
            raise ValueError(
                f"grace_blocks ({self.grace_blocks}) exceeds horizon_blocks "
                f"({self.horizon_blocks}); the grace period cannot outlast follow-up"
            )
        return self


class FeasibilityGate(_Strict):
    min_early: int = Field(ge=0)
    min_never: int = Field(ge=0)
    min_events: int = Field(ge=0)


class SplitConfig(_Strict):
    train_year_groups: list[str] = Field(min_length=1)
    test_year_groups: list[str] = Field(min_length=1)
    group_by: str = "subject_id"

    @model_validator(mode="after")
    def _no_overlap(self) -> SplitConfig:
        overlap = set(self.train_year_groups) & set(self.test_year_groups)
        if overlap:
            raise ValueError(f"year groups appear in both train and test: {sorted(overlap)}")
        return self


class PartAConfig(_Strict):
    model: str = "xgboost"
    faithful_replication: dict[str, Any] = Field(default_factory=dict)
    corrected: dict[str, Any] = Field(default_factory=dict)


class PartBConfig(_Strict):
    n_folds: int = Field(ge=2, le=20)
    ps_trim: tuple[float, float]
    smd_threshold: float = Field(gt=0)
    weight_truncation_quantile: float = Field(gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _trim_ordered(self) -> PartBConfig:
        lo, hi = self.ps_trim
        if not 0.0 < lo < hi < 1.0:
            raise ValueError(f"ps_trim must satisfy 0 < lo < hi < 1, got {self.ps_trim}")
        return self


class RssmConfig(_Strict):
    latent_etiology: bool = True
    K: int = Field(ge=1, le=12)
    deter_dim: int = Field(gt=0)
    stoch_dim: int = Field(gt=0)
    hidden: int = Field(gt=0)
    kl_free_nats: float = Field(ge=0)
    kl_balance: Probability
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    lr: float = Field(gt=0, lt=1)
    imagine_samples: int = Field(gt=0)
    device: Literal["auto", "cpu", "cuda", "mps"] = "cpu"
    patience: int = Field(default=20, gt=0)

    @model_validator(mode="after")
    def _determinism_warning(self) -> RssmConfig:
        # CPU is the only backend where torch.use_deterministic_algorithms is honoured
        # end to end, so it is the reference for R0. Other devices are permitted but
        # their trials are recorded at R1 tolerance; see docs/ENVIRONMENT.md.
        return self


class PartCConfig(_Strict):
    eps: float = Field(gt=0.0, lt=0.5)
    is_clip: float = Field(gt=1.0)
    behavior_prob_floor: float = Field(gt=0.0, lt=0.5)
    K: int = Field(ge=2, le=12)
    min_ess_fraction: Probability
    elicited_sensitivity: Probability
    elicited_confusion: list[list[float]] | None = None
    min_rows_per_action: int = Field(default=30, ge=1)
    behavior_check_tolerance: float = Field(default=0.01, gt=0)
    rssm: RssmConfig


class CompareConfig(_Strict):
    delta: float = Field(gt=0.0, lt=1.0)
    n_boot: int = Field(ge=1)
    alpha: float = Field(gt=0.0, lt=0.5)
    refit_belief_in_bootstrap: bool = True


class SimBenchmarkConfig(_Strict):
    seeds: int = Field(ge=1)
    ns: list[int] = Field(min_length=1)
    gammas: list[float] = Field(min_length=1)
    include_randomized: bool = True
    eps: float = Field(gt=0.0, lt=0.5)
    n_truth: int = Field(ge=1000)

    @model_validator(mode="after")
    def _positive_ns(self) -> SimBenchmarkConfig:
        if any(n <= 0 for n in self.ns):
            raise ValueError(f"sim_benchmark.ns must all be positive, got {self.ns}")
        if any(g < 0 for g in self.gammas):
            raise ValueError(f"sim_benchmark.gammas must be non-negative, got {self.gammas}")
        return self


class ReproConfig(_Strict):
    tolerance_cpu: float = Field(default=1e-6, gt=0)
    tolerance_gpu: float = Field(default=1e-3, gt=0)
    trials_fast: int = Field(default=3, ge=1)
    trials_full: int = Field(default=12, ge=1)


class HarnessConfig(_Strict):
    results_root: str = "results"
    lease_timeout_s: int = Field(default=1800, gt=0)
    heartbeat_s: int = Field(default=30, gt=0)
    max_retries: int = Field(default=1, ge=0)
    budget_core_hours: float = Field(default=48.0, gt=0)
    omp_num_threads: int = Field(default=1, ge=1)


class Config(_Strict):
    """The resolved, validated configuration for one run."""

    seed: int
    paths: PathsConfig
    cohort: CohortConfig
    feasibility_gate: FeasibilityGate
    split: SplitConfig
    partA: PartAConfig
    partB: PartBConfig
    partC: PartCConfig
    compare: CompareConfig
    sim_benchmark: SimBenchmarkConfig
    repro: ReproConfig = Field(default_factory=ReproConfig)
    harness: HarnessConfig = Field(default_factory=HarnessConfig)

    @model_validator(mode="after")
    def _cross_field(self) -> Config:
        if self.partC.rssm.K != self.partC.K and self.partC.rssm.latent_etiology:
            raise ValueError(
                f"partC.K ({self.partC.K}) and partC.rssm.K ({self.partC.rssm.K}) disagree; "
                "the belief model and the world model must use the same number of etiology "
                "classes or their alignment numbers are not comparable"
            )
        if self.compare.delta <= 0:
            raise ValueError("compare.delta must be positive; a non-positive equivalence margin "
                             "makes every TOST verdict 'inconclusive'")
        return self
