# Superseded: produced from a dirty worktree

Every manifest in here records `dirty: true`, or a commit that does not describe the code
that ran. `Manifest.traceable` is False for them and `make paper` refuses to build a figure
from any of them, which is the harness working correctly.

The cause was operator error, not a code defect: development continued in the working tree
while sweeps were running. EXP-01 lost 190 of its 300 trials this way — the headline
simulation benchmark was 63% unreproducible and nothing said so until
`mtg.audit.checks.untraceable_runs` was written.

Kept rather than deleted, per the analysis plan. **Do not read these numbers.** They are
here so the record of what was run is complete, and so the re-run can be compared against
them if anyone wants to know whether the defects changed the answer.

Re-run from a clean tree at commit `ebdf683` or later.
