"""Pre-specified development-stage profile ablation + tolerance sensitivity experiment."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import subprocess
from concurrent.futures import ProcessPoolExecutor

from sim_2_stochastic_actions import NegotiationModel


class _NullCollector:
    def collect(self, model):
        return None


def _disable_logging_only(model):
    """Disable trajectory storage for high-volume outcome benchmarks.

    DataCollector and agent_history are reporting-only in this model. Replacing
    their writes with no-ops materially speeds Monte Carlo runs without touching
    any state used by action selection, mediation, or termination.
    """
    model.datacollector = _NullCollector()
    model.record_agent_states = lambda: None


DYADS = [("HC", "LC"), ("LC", "HC"), ("HC", "HC"), ("LC", "LC")]
PROFILE_MODES = ["full", "communication_only"]
DEFAULT_TOLERANCES = [0.10, 0.20, 0.30, 0.40]


def _git_blob_hash(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def _git_text(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    p = k / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    half = z * math.sqrt((p*(1-p) + z*z/(4*n))/n) / den
    return [round(max(0.0, center-half), 4), round(min(1.0, center+half), 4)]


def _run_one(seed, profile_mode, tolerance, mediator, claimant_context, grantor_context,
             num_turns, issue_value):
    model = NegotiationModel(
        seed=seed,
        profile_mode=profile_mode,
        communication_tolerance=tolerance,
        mediator=mediator,
        claimant_context=claimant_context,
        grantor_context=grantor_context,
        num_turns=num_turns,
        issue_value=issue_value,
    )
    _disable_logging_only(model)
    with contextlib.redirect_stdout(io.StringIO()):
        model.finalize_initial_state()
        while model.running:
            model.step()
    if model.agreement_reached:
        outcome = "agreement"
    elif model.termination_reason == "stochastic_withdraw":
        outcome = "stochastic_withdraw"
    elif model.termination_reason == "max_turns" or (
        not model.deadlock_occurred and not model.agreement_reached
    ):
        outcome = "timeout"
    else:
        outcome = "threshold_deadlock"
    return model, outcome


def _run_cell(job):
    (mode, tolerance, claimant_context, grantor_context, mediator,
     n, seed_start, num_turns, issue_value) = job
    outcomes = {"agreement":0, "threshold_deadlock":0,
                "stochastic_withdraw":0, "timeout":0}
    turns, gaps = [], []
    by_role, by_context = {}, {}
    for seed in range(seed_start, seed_start + n):
        model, outcome = _run_one(
            seed, mode, tolerance, mediator, claimant_context, grantor_context,
            num_turns, issue_value,
        )
        outcomes[outcome] += 1
        turns.append(model.current_turn)
        gaps.append(model.current_gap())
        if outcome == "threshold_deadlock":
            role = model.termination_actor_role
            context = model.termination_actor_context
            by_role[role] = by_role.get(role, 0) + 1
            by_context[context] = by_context.get(context, 0) + 1
    key = (
        f"mode={mode}|tol={tolerance:.2f}|"
        f"{claimant_context}claimant_{grantor_context}grantor|mediator={mediator}"
    )
    result = {
        "profile_mode": mode,
        "communication_tolerance": tolerance,
        "claimant_context": claimant_context,
        "grantor_context": grantor_context,
        "mediator": mediator,
        "n": n,
        "seed_range": [seed_start, seed_start+n-1],
        "outcomes": outcomes,
        "rates": {k: round(v/n, 4) for k,v in outcomes.items()},
        "rates_ci": {k: _wilson(v,n) for k,v in outcomes.items()},
        "mean_turns": round(statistics.fmean(turns), 2),
        "median_turns": round(statistics.median(turns), 2),
        "mean_final_gap": round(statistics.fmean(gaps), 3),
        "threshold_cause_by_role": by_role,
        "threshold_cause_by_context": by_context,
    }
    return key, result


def run_experiment(n: int, seed_start: int, tolerances: list[float], num_turns: int,
                   issue_value: float, profile_modes: list[str] | None = None,
                   workers: int = 4) -> dict:
    modes = PROFILE_MODES if profile_modes is None else profile_modes
    jobs = [
        (mode, tolerance, cc, gc, mediator, n, seed_start, num_turns, issue_value)
        for mode in modes
        for tolerance in tolerances
        for cc, gc in DYADS
        for mediator in (False, True)
    ]
    if workers <= 1:
        pairs = map(_run_cell, jobs)
    else:
        executor = ProcessPoolExecutor(max_workers=workers)
        pairs = executor.map(_run_cell, jobs)
    try:
        results = dict(pairs)
    finally:
        if workers > 1:
            executor.shutdown()
    return results


def _write_markdown(path: Path, results: dict, meta: dict):
    lines = [
        "# Profile ablation and communication-tolerance sensitivity",
        "",
        "**Development-stage exploratory mechanism analysis. Not final manuscript results.**",
        "",
        "This output implements the frozen `ABLATION_SENSITIVITY_PLAN.md`. No parameter values in this run were selected after inspecting these outcomes.",
        "",
        "## Provenance",
        "",
        f"- Git branch: `{meta.get('branch')}`",
        f"- HEAD commit at run start: `{meta.get('commit')}`",
        f"- Model git-blob hash: `{meta['model_blob_hash']}`",
        f"- N per cell: {meta['n']:,}",
        f"- Common seed range: `{meta['seed_start']}`–`{meta['seed_end']}`",
        f"- Tolerances: {', '.join(f'{x:.2f}' for x in meta['tolerances'])}",
        "",
        "## Default tolerance (0.20): full vs communication-only",
        "",
        "| mode | claimant | grantor | mediator | agreement | threshold | withdrawal | timeout | mean turns | mean final gap |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = list(results.values())
    for r in rows:
        if abs(r["communication_tolerance"] - 0.20) > 1e-12:
            continue
        o=r["outcomes"]
        lines.append(
            f"| {r['profile_mode']} | {r['claimant_context']} | {r['grantor_context']} | "
            f"{'on' if r['mediator'] else 'off'} | {o['agreement']} ({100*r['rates']['agreement']:.1f}%) | "
            f"{o['threshold_deadlock']} ({100*r['rates']['threshold_deadlock']:.1f}%) | "
            f"{o['stochastic_withdraw']} ({100*r['rates']['stochastic_withdraw']:.1f}%) | "
            f"{o['timeout']} | {r['mean_turns']:.2f} | {r['mean_final_gap']:.3f} |"
        )
    lines += [
        "",
        "## Agreement-rate tolerance sensitivity",
        "",
        "| mode | tolerance | claimant | grantor | mediator | agreement |",
        "|---|---:|---|---|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['profile_mode']} | {r['communication_tolerance']:.2f} | "
            f"{r['claimant_context']} | {r['grantor_context']} | "
            f"{'on' if r['mediator'] else 'off'} | {100*r['rates']['agreement']:.1f}% |"
        )
    lines += [
        "",
        "Wilson 95% CIs, termination composition, turns, gaps, and threshold attribution are stored in the JSON output.",
        "",
        "## Interpretation guardrails",
        "",
        "- Do not interpret `full` HC-HC vs LC-LC differences as caused by communication alone.",
        "- `communication_only` is a mechanistic ablation, not a validated empirical cultural profile.",
        "- No primary table pools HC-HC and LC-LC into one mono-context category.",
        "- Tolerance sensitivity is descriptive robustness analysis, not a search for the most favorable parameter value.",
    ]
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed-start", type=int, default=46000000)
    ap.add_argument("--num-turns", type=int, default=100)
    ap.add_argument("--issue-value", type=float, default=100.0)
    ap.add_argument("--tolerances", type=float, nargs="+", default=DEFAULT_TOLERANCES)
    ap.add_argument("--profile-modes", nargs="+", choices=PROFILE_MODES, default=PROFILE_MODES)
    ap.add_argument("--workers", type=int, default=4, help="Parallel condition workers (default 4; use 1 for sequential)")
    ap.add_argument("--output-prefix", default="ablation_sensitivity_results")
    args=ap.parse_args()
    tolerances=[float(x) for x in args.tolerances]
    results=run_experiment(args.n,args.seed_start,tolerances,args.num_turns,args.issue_value,args.profile_modes,args.workers)
    meta={
        "branch":_git_text("branch","--show-current"),
        "commit":_git_text("rev-parse","HEAD"),
        "model_blob_hash":_git_blob_hash(Path("sim_2_stochastic_actions.py")),
        "n":args.n,
        "seed_start":args.seed_start,
        "seed_end":args.seed_start+args.n-1,
        "num_turns":args.num_turns,
        "issue_value":args.issue_value,
        "tolerances":tolerances,
        "profile_modes":args.profile_modes,
        "total_simulations":len(args.profile_modes)*len(tolerances)*len(DYADS)*2*args.n,
        "workers": args.workers,
    }
    payload={"metadata":meta,"conditions":results}
    Path(args.output_prefix+".json").write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
    _write_markdown(Path(args.output_prefix+".md"),results,meta)
    print(f"Wrote {args.output_prefix}.json and {args.output_prefix}.md")
    print(f"Total simulations: {meta['total_simulations']:,}")
    # Compact default-tolerance readout only.
    for r in results.values():
        if abs(r["communication_tolerance"]-0.20) < 1e-12:
            print(
                f"{r['profile_mode']:18s} {r['claimant_context']}-{r['grantor_context']} "
                f"med={'on' if r['mediator'] else 'off'} agreement={100*r['rates']['agreement']:.1f}% "
                f"threshold={100*r['rates']['threshold_deadlock']:.1f}% "
                f"withdraw={100*r['rates']['stochastic_withdraw']:.1f}%"
            )

if __name__ == "__main__":
    main()
