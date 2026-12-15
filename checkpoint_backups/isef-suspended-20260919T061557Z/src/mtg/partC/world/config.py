"""World-model configuration: one dataclass, one switch per design bet.

Every bet in the build specification is an independently ablatable boolean here, so the
ablation ladder B0 -> B1 -> B2 -> B3 -> bets is produced by flipping fields rather than
by maintaining parallel models that drift apart.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class WorldModelConfig:
    """Architecture, objective and ablation switches.

    Baselines:
        B2 -- reconstruction RSSM with the etiology latent: all bets off.
        B3 -- B2 without the etiology latent: `latent_etiology=False`.

    Bets (Section 8.7 of the build specification):
        bet1_jepa        joint-embedding predictive dynamics with an EMA target encoder
        bet2_anchor      identifiable static-cause factorisation
        bet3_voi         value-of-information head
        bet4_balance     treatment-balanced latents via gradient reversal
        bet5_ensemble    epistemic uncertainty from a bootstrapped head ensemble
        bet6_decision    value-equivalent training: supervise the open-loop rollout
        bet7_bisim       outcome-relevant latent geometry via a bisimulation metric

    Bets 6 and 7 are not in the original specification. They were added after the
    measurement in docs/reports/P5_world_model.md showed that every reconstruction-trained
    variant, JEPA included, attenuated the imagined policy contrast: nothing in the
    objective asked the model to get a *decision* right, only to predict observations.
    See docs/reports/P7_beyond_jepa.md for the argument and the pre-registered criteria.
    """

    # -- architecture
    deter_dim: int = 64
    stoch_dim: int = 16
    hidden: int = 128
    K: int = 4
    latent_etiology: bool = True
    repr_dim: int = 32
    # Which block's filtered belief q(e | o_<=t) conditions an imagined rollout.
    # -1 is the smoothed belief at the last block: it conditions a counterfactual that
    # starts at block 0 on observations from blocks 1..T-1, which under a different
    # policy would not have occurred. 0 is the causally admissible choice for E1.
    # Kept as a switch, not a silent change, because it is a measurable design bet.
    belief_block: int = -1

    # -- objective
    kl_free_nats: float = 1.0
    kl_balance: float = 0.8
    consistency_weight: float = 0.1

    # -- bet 1: joint-embedding predictive dynamics
    bet1_jepa: bool = False
    jepa_weight: float = 1.0
    ema_decay: float = 0.99
    vicreg_var_weight: float = 1.0
    vicreg_cov_weight: float = 0.04
    vicreg_target_std: float = 1.0
    mask_following: bool = True
    recon_weight_when_jepa: float = 0.1

    # -- bet 2: identifiable static-cause factorisation
    bet2_anchor: bool = False
    anchor_weight: float = 1.0
    proxy_weight: float = 0.5
    etiology_bottleneck: int = 8

    # -- bet 3: value-of-information head
    bet3_voi: bool = False
    voi_weight: float = 0.5

    # -- bet 4: treatment-balanced latents
    bet4_balance: bool = False
    balance_weight: float = 1.0
    grl_lambda: float = 1.0

    # -- bet 5: epistemic uncertainty from a bootstrapped ensemble of heads
    bet5_ensemble: bool = False
    ensemble_size: int = 5
    ensemble_bootstrap_p: float = 0.8

    # -- bet 6: value-equivalent (decision-aware) training
    bet6_decision: bool = False
    decision_weight: float = 1.0
    decision_samples: int = 1
    # The open-loop term supervises the same terminal label as the teacher-forced term, so
    # at the pre-registered weights the outcome carries twice its usual weight against the
    # rest of the ELBO -- which changes the model for a reason unrelated to the bet's
    # mechanism. This scales the teacher-forced terminal term so the total outcome weight
    # can be held fixed; 0.0 supervises the outcome ONLY on the open-loop path, the purest
    # form of value equivalence. Added after a single development-seed run showed the
    # pre-registered weighting collapsing the policy span, and the arms that use it are
    # labelled exploratory for that reason.
    decision_teacher_weight: float = 1.0
    # How many leading blocks of the open-loop rollout draw from the POSTERIOR before the
    # prior takes over. 0 is the pure open-loop path. This exists to test a mechanism, not
    # to tune: if supervising an uninformative rollout pushes the outcome head toward the
    # marginal rate -- which is what a collapsed policy contrast looks like -- then warming
    # the first blocks should restore the contrast monotonically. A dose-response across
    # 0, 1, 2 either confirms that reading or refutes it.
    decision_warm_blocks: int = 0

    # -- bet 7: bisimulation-metric latent geometry
    bet7_bisim: bool = False
    bisim_weight: float = 0.5
    bisim_gamma: float = 0.99
    value_weight: float = 1.0

    # -- optimisation
    epochs: int = 200
    batch_size: int = 64
    lr: float = 3e-4
    patience: int = 20
    grad_clip: float = 100.0
    val_frac: float = 0.15
    device: str = "cpu"
    imagine_samples: int = 256
    train_fraction: float = 1.0

    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def variant(self) -> str:
        """Short name identifying this ablation, used as the trial variant."""
        if not self.latent_etiology:
            return "B3_nolatent"
        bets = [n for n, on in (
            ("jepa", self.bet1_jepa), ("anchor", self.bet2_anchor), ("voi", self.bet3_voi),
            ("balance", self.bet4_balance), ("ens", self.bet5_ensemble),
            ("decision", self.bet6_decision), ("bisim", self.bet7_bisim)) if on]
        return "B2_recon" if not bets else "+".join(bets)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, m: dict[str, Any]) -> WorldModelConfig:
        """Build from a config mapping, ignoring keys this dataclass does not define.

        Lets `configs/default.yaml`'s `partC.rssm` block drive the world model without
        the two having to be kept in lockstep field by field.
        """
        alias = {"deter_dim": "deter_dim", "stoch_dim": "stoch_dim"}
        known = {f for f in cls.__dataclass_fields__}
        clean = {alias.get(k, k): v for k, v in m.items() if alias.get(k, k) in known}
        return cls(**clean)
