"""Standing audit: the checks that would have caught the defects found so far.

Every check here exists because something real got through. None of them is hypothetical.

    dead_parameters      `imagine_risk(seed=...)` was accepted, documented across two
                         docstrings as delivering common random numbers with a measured
                         23% variance reduction, and never read by the function body. The
                         feature was dead in every committed run.
    silent_switches      `bet5_ensemble` was a field on the config and a term in the
                         variant name with no implementation behind it. Flipping it
                         renamed a run and changed nothing, so an "ensemble" row in the
                         ablation ladder would have been a duplicate of the baseline.
    feature_parity       the world model's encoder did not receive `worked`, which the
                         off-policy estimators carry in their state. The action reached
                         the outcome only through five recurrent steps and every imagined
                         policy contrast came out at 17% of truth, with all three
                         mandatory diagnostics passing.
    tied_recurrent_core  G-Net was written with an `nn.GRU` for training beside an
                         `nn.GRUCell` for the rollout. They hold separate parameters, so
                         the baseline rolled out on an untrained cell and would have lost
                         for a reason that had nothing to do with the method.
    code_drift           the registry detects *config* drift within an experiment but not
                         *code* drift, so half a sweep can run on one version of the
                         imagination path and half on another with nothing complaining.
    degenerate_contrast  a run whose action channel is shut cannot express a contrast in
                         either direction, whatever its loss curve says.

The point of writing them down as executable checks rather than as a list in a document is
that a document does not fail. `make audit` does.
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SKIP_ARGS = {"self", "cls", "args", "kwargs"}
ALLOW_MARKER = "audit: unused-ok"


def _is_stub(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True for a declaration with no implementation: a Protocol, an ABC, an overload.

    Such a body cannot read any parameter, so reporting every one of them is noise that
    trains the reader to skim the audit -- which is how the real findings get missed.
    """
    body = list(node.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body:
        return True
    if len(body) > 1:
        return False
    only = body[0]
    if isinstance(only, ast.Pass):
        return True
    if isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant) \
            and only.value.value is Ellipsis:
        return True
    return bool(isinstance(only, ast.Raise) and isinstance(only.exc, (ast.Name, ast.Call))
                and "NotImplementedError" in ast.unparse(only))


@dataclass(frozen=True)
class Finding:
    """One audit failure, located precisely enough to act on without searching."""

    check: str
    severity: str  # "error" | "warning"
    where: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.severity:7s}] {self.check}: {self.where} -- {self.detail}"


def _iter_py(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def dead_parameters(src_root: Path) -> list[Finding]:
    """Named parameters a function never reads.

    A parameter that is accepted, documented and ignored is worse than a missing one: the
    caller believes the behaviour is in effect, and the docstring says so. Parameters
    prefixed with an underscore are exempt, as are functions carrying an `audit:
    unused-ok` comment, which is how an interface-compatibility argument declares itself.
    """
    findings: list[Finding] = []
    for path in _iter_py(src_root):
        text = path.read_text()
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:  # pragma: no cover - a syntax error fails the build first
            findings.append(Finding("dead_parameters", "error", str(path), f"unparseable: {exc}"))
            continue
        lines = text.splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            span = "\n".join(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])
            if ALLOW_MARKER in span:
                continue
            if node.name.startswith("__") and node.name.endswith("__"):
                continue  # protocol signatures are fixed by the language, not by us
            if _is_stub(node):
                continue
            if node.name.startswith("__") and node.name.endswith("__"):
                continue  # protocol signatures are fixed by the language, not by us
            if _is_stub(node):
                continue
            a = node.args
            names = [x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs)]
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            used |= {n.arg for n in ast.walk(node) if isinstance(n, ast.keyword) and n.arg}
            for name in names:
                if name in SKIP_ARGS or name.startswith("_"):
                    continue
                if name not in used:
                    findings.append(Finding(
                        "dead_parameters", "error", f"{path}:{node.lineno} {node.name}()",
                        f"parameter {name!r} is never read in the body"))
    return findings


def silent_switches(src_root: Path) -> list[Finding]:
    """Config fields that nothing in the package reads.

    A switch with no implementation behind it produces a differently-named duplicate of
    the baseline, which then enters the ablation ladder as if it were evidence.
    """
    cfg_path = src_root / "partC" / "world" / "config.py"
    if not cfg_path.exists():
        return []
    tree = ast.parse(cfg_path.read_text())
    fields: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "WorldModelConfig":
            fields = [s.target.id for s in node.body
                      if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)]
    consumers = "\n".join(p.read_text() for p in _iter_py(src_root)
                          if p.resolve() != cfg_path.resolve())
    exempt = {"extra", "device"}
    return [Finding("silent_switches", "error", f"WorldModelConfig.{f}",
                    "declared but read nowhere outside config.py")
            for f in fields if f not in exempt and f"cfg.{f}" not in consumers
            and f'"{f}"' not in consumers]


def feature_parity(src_root: Path) -> list[Finding]:
    """The world model and every baseline must build the same history vector.

    Checked by dimension rather than by eye: `history_input_dim` in the baselines and
    `emb_in` in the world model are both `2J + 1 + (R + 1) + S + 2`, and if one gains a
    field without the other the two models are no longer being compared on equal inputs.
    """
    model = (src_root / "partC" / "world" / "model.py").read_text()
    common = (src_root / "baselines" / "common.py").read_text()
    wm = "emb_in = 2 * obs_dim + 1 + (n_results + 1) + static_dim + 2"
    bl = "return 2 * obs_dim + 1 + (n_results + 1) + static_dim + 2"
    out: list[Finding] = []
    if wm not in model:
        out.append(Finding("feature_parity", "error", "world/model.py",
                           "the encoder input width changed; update baselines/common.py "
                           "to match or the comparison is no longer like for like"))
    if bl not in common:
        out.append(Finding("feature_parity", "error", "baselines/common.py",
                           "history_input_dim no longer matches the world model's encoder"))
    return out


def _first_arg_source(call: ast.Call) -> str:
    return ast.unparse(call.args[0]) if call.args else ""


def tied_recurrent_core(src_root: Path) -> list[Finding]:
    """An `nn.GRU` and an `nn.GRUCell` built over the *same* input are two cores for one job.

    They look interchangeable and hold separate parameters, so a model that trains through
    one and rolls out through the other evaluates weights it never fitted. Matching on the
    input expression rather than on mere co-occurrence is deliberate: a sequence encoder
    beside a transition cell is normal and correct, and flagging that would train the
    reader to ignore the check.
    """
    out: list[Finding] = []
    for path in _iter_py(src_root):
        if path.name == "checks.py":
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        seq: dict[str, int] = {}
        cell: dict[str, int] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            name = node.func.attr
            target = seq if name == "GRU" else cell if name == "GRUCell" else None
            if target is not None:
                target[_first_arg_source(node)] = node.lineno
        for arg, line in sorted(seq.items()):
            if arg and arg in cell:
                out.append(Finding(
                    "tied_recurrent_core", "error", f"{path}:{line}",
                    f"nn.GRU and nn.GRUCell are both built over {arg!r}; they do not share "
                    "parameters, so one of the two paths runs on weights that were never "
                    "trained. Use one core for one recurrence."))
    return out


def code_drift(results_root: Path) -> list[Finding]:
    """Trials in one experiment that were produced by different code.

    The registry hashes the config, so a config change inside a sweep is caught. Nothing
    hashes the source, so a code change mid-sweep leaves half the cells on one
    implementation and half on another, and a paired contrast across that boundary is
    measuring the edit.
    """
    out: list[Finding] = []
    by_exp: dict[str, dict[str, int]] = {}
    for manifest in sorted(results_root.glob("EXP-*/*/manifest.json")):
        try:
            m = json.loads(manifest.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        exp = manifest.parent.parent.name
        commit = str(m.get("git_commit", "unknown"))
        by_exp.setdefault(exp, {})
        by_exp[exp][commit] = by_exp[exp].get(commit, 0) + 1
    for exp, commits in sorted(by_exp.items()):
        if len(commits) > 1:
            listing = ", ".join(f"{c[:8]}={n}" for c, n in sorted(commits.items()))
            out.append(Finding(
                "code_drift", "error", exp,
                f"{len(commits)} source versions inside one experiment: {listing}. "
                "Supersede the older rows or re-run the experiment on one version."))
    return out


def untraceable_runs(results_root: Path) -> list[Finding]:
    """Completed runs whose manifest says the worktree was dirty.

    A dirty tree means the recorded commit does not describe the code that ran, so the
    result cannot be reproduced from the repository. `make paper` already refuses such a
    run, but it refuses it at the end, after the compute has been spent. This reports it
    at audit time.

    Hit for real: development continued in the working tree while a 1025-trial sweep was
    running, and every trial it produced came out `traceable = false`. The harness was
    right and the operator was wrong. Edits wait for the sweep.
    """
    bad: dict[str, int] = {}
    total = 0
    for manifest in sorted(results_root.glob("EXP-*/*/manifest.json")):
        try:
            m = json.loads(manifest.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        total += 1
        if m.get("dirty") or m.get("git_commit") == "no-git" or m.get("commit") == "no-git":
            exp = manifest.parent.parent.name
            bad[exp] = bad.get(exp, 0) + 1
    return [Finding("untraceable_runs", "error", exp,
                    f"{n} completed runs recorded from a dirty worktree; the commit does "
                    "not describe the code that ran, so they cannot be reproduced and "
                    "`make paper` will refuse them")
            for exp, n in sorted(bad.items())]


def degenerate_contrast(results_root: Path, min_gap: float = 0.005,
                        min_recovery: float = 0.5) -> list[Finding]:
    """Completed runs whose imagined policy contrast cannot be trusted in either direction.

    `terminal_total_gap` needs no ground truth and is the check that transfers to real
    data. `contrast_recovery` exists only in simulation and is reported as a warning,
    because a low value there is a finding about the model rather than a defect in it --
    unless it is low for *every* variant, which is what an implementation defect looks
    like and is why the count is printed rather than each row.
    """
    out: list[Finding] = []
    closed = 0
    low = 0
    total = 0
    for metrics_path in sorted(results_root.glob("EXP-*/*/metrics.json")):
        try:
            m = json.loads(metrics_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if "terminal_total_gap" not in m:
            continue
        total += 1
        gap = m.get("terminal_total_gap")
        rec = m.get("contrast_recovery")
        if isinstance(gap, (int, float)) and abs(gap) < min_gap:
            closed += 1
        if isinstance(rec, (int, float)) and rec == rec and rec < min_recovery:
            low += 1
    if total and closed:
        out.append(Finding("degenerate_contrast", "error", f"{closed}/{total} runs",
                           "the action channel is shut: these runs cannot distinguish a "
                           "null effect from an effect they failed to learn"))
    if total and low > total // 2:
        out.append(Finding("degenerate_contrast", "warning", f"{low}/{total} runs",
                           f"recover under {min_recovery:.0%} of the true policy spread; "
                           "a majority failing this looks like a defect, not a result"))
    return out


def run_all(src_root: Path, results_root: Path) -> list[Finding]:
    """Every check, in the order a reader should care about them."""
    findings: list[Finding] = []
    findings += feature_parity(src_root)
    findings += silent_switches(src_root)
    findings += dead_parameters(src_root)
    findings += tied_recurrent_core(src_root)
    if results_root.exists():
        findings += code_drift(results_root)
        findings += untraceable_runs(results_root)
        findings += degenerate_contrast(results_root)
    return findings


def report(findings: list[Finding]) -> dict[str, Any]:
    """A machine-readable summary, so the audit can be tracked over time rather than read once."""
    return {
        "n_findings": len(findings),
        "n_errors": sum(1 for f in findings if f.severity == "error"),
        "by_check": {c: sum(1 for f in findings if f.check == c)
                     for c in sorted({f.check for f in findings})},
        "findings": [{"check": f.check, "severity": f.severity, "where": f.where,
                      "detail": f.detail} for f in findings],
    }
