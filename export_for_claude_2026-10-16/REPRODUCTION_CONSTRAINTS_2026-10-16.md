# Full reproduction constraint

Status: NOT_COMPUTED.

The script invokes tests that read examples/ synthetic fixtures. Its frozen-input rebuild invokes build_three_day_neftel_pilot.py with a default gate input under examples/. Task Rule 5 forbids synthetic data and anything under examples/. The unchanged full reproduction pipeline cannot be executed under that constraint.

- scripts/reproduce_all.sh:48: `run python -m pytest -q`
- scripts/reproduce_all.sh:53: `run python scripts/verify_pilot_inputs.py --output "$ROOT/input_verification.json"`
- scripts/verify_pilot_inputs.py:90: `"scripts/build_three_day_neftel_pilot.py",`
- scripts/build_three_day_neftel_pilot.py:407: `"--gate-input", type=Path, default=Path("examples/validator_gate_input.jsonl")`
- tests/test_week2.py:17: `fixture = Path(__file__).parents[1] / "examples/grn_edge.synthetic.jsonl"`
- tests/test_validator.py:27: `Path("examples/validator_gate_input.jsonl"),`
- tests/test_validator.py:76: `Path("examples/validator_gate_input.jsonl"),`
- tests/test_validator.py:80: `gold_outcomes_path=Path("examples/validator_gold.synthetic.jsonl"),`
- tests/test_validator.py:113: `Path("examples/validator_gate_input.jsonl"),`

Existing rule threshold sweep, held-out instability-model fit, and reviewer cross-cancer rule pipeline; required numerical checkpoints reproduce. No new full encoder matrix or same-universe backbone nomination was completed.

Use CLAUDE_MENTOR_REVISION_FINAL_2026-10-16.zip. The earlier archive and manifest remain unchanged. MANIFEST_FINAL_2026-10-16.txt covers the supplemented flat export.
