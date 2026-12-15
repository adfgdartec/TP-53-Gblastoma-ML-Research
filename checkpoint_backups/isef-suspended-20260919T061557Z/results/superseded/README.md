# Superseded results

Kept, not deleted: the analysis plan forbids discarding results, and a superseded run is
evidence about a defect rather than noise.

## `pre-worked-history-fix/`

World-model trials EXP-11 through EXP-19 produced before the world model was given the
workup-history signal (`worked`) as an explicit input to its encoder, dynamics and outcome
head.

**The defect.** The off-policy estimators carry `worked` in their evaluation state and
recover the policy effect. The world model did not, so an action at block 0 reached the
terminal outcome only through five GRU steps. Its imagined risks under `early`, `never`
and `delay_then_usual` were all approximately 0.33 when the simulator's truth spans
0.313 to 0.363 -- the model reproduced **17% of the true policy effect**, so every
model-based contrast was attenuated toward zero by construction.

**Measured effect of the fix**, three data seeds at n = 1900:

| | policy spread recovered | E2 bias |
|---|---|---|
| before | 17% of truth | +5.33 pp |
| after | 67% of truth | +1.62 pp |

**Why these numbers must not be used.** Every design-bet comparison in this directory was
run against an attenuated baseline, so a bet that improved the representation had almost
no contrast left to improve. The Bet 1 verdict computed here is not informative about
Bet 1; it is informative about the defect.

**What is still valid from this directory.** The anti-collapse evidence, which does not
depend on the contrast: VICReg on gives per-dimension representation sd 1.016 with 0/25
runs collapsed, VICReg off gives 0.062 with 25/25 collapsed. And the variance
decomposition finding that the model-based estimate was driven by initialisation rather
than by the patient draw.
