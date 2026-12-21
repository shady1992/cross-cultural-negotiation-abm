import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import statistics
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run_ablation_sensitivity import _disable_logging_only, _wilson
from sim_2_stochastic_actions import COMPONENT_NAMES, DEFAULT_ACTION_PARAMS, NegotiationModel

DYADS = [("HC", "LC"), ("LC", "HC"), ("HC", "HC"), ("LC", "LC")]
ADD_MODES = [f"comm_add_{c}" for c in COMPONENT_NAMES]
DROP_MODES = [f"full_without_{c}" for c in COMPONENT_NAMES]
COMPONENT_MODES = ["full", "communication_only", *ADD_MODES, *DROP_MODES]
ANCHORS = ["full", "communication_only"]
TOLERANCE = 0.20


def _git_blob_hash(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def _git_text(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _outcome(model):
    if model.agreement_reached:
        return "agreement"
    if model.termination_reason == "stochastic_withdraw":
        return "stochastic_withdraw"
    if model.termination_reason == "max_turns" or (
        not model.deadlock_occurred and not model.agreement_reached
    ):
        return "timeout"
    return "threshold_deadlock"


def _run_one(seed, mode, mediator, claimant_context, grantor_context, num_turns, issue_value,
             action_overrides=None, hc_directness=0.20, lc_directness=0.15):
    model = NegotiationModel(
        seed=seed,
        profile_mode=mode,
        communication_tolerance=TOLERANCE,
        mediator=mediator,
        claimant_context=claimant_context,
        grantor_context=grantor_context,
        num_turns=num_turns,
        issue_value=issue_value,
        hc_harden_directness_multiplier=hc_directness,
        lc_harden_directness_multiplier=lc_directness,
    )
    if action_overrides:
        model.action_params.update(action_overrides)
    _disable_logging_only(model)
    with contextlib.redirect_stdout(io.StringIO()):
        model.finalize_initial_state()
        while model.running:
            model.step()
    return model, _outcome(model)


def _cell(job):
    (analysis, setting, mode, cc, gc, mediator, n, seed_start, num_turns, issue_value,
     overrides, hc_directness, lc_directness) = job
    counts = {"agreement": 0, "threshold_deadlock": 0, "stochastic_withdraw": 0, "timeout": 0}
    turns, gaps, records = [], [], []
    by_role, by_context = {}, {}
    for seed in range(seed_start, seed_start + n):
        model, outcome = _run_one(
            seed, mode, mediator, cc, gc, num_turns, issue_value,
            action_overrides=overrides,
            hc_directness=hc_directness,
            lc_directness=lc_directness,
        )
        counts[outcome] += 1
        turns.append(model.current_turn)
        gaps.append(model.current_gap())
        if outcome == "threshold_deadlock":
            role = model.termination_actor_role
            context = model.termination_actor_context
            by_role[role] = by_role.get(role, 0) + 1
            by_context[context] = by_context.get(context, 0) + 1
        records.append({
            "analysis": analysis,
            "setting": setting,
            "profile_mode": mode,
            "seed": seed,
            "claimant_context": cc,
            "grantor_context": gc,
            "mediator": int(mediator),
            "outcome": outcome,
            "agreement": int(outcome == "agreement"),
            "threshold_deadlock": int(outcome == "threshold_deadlock"),
            "stochastic_withdraw": int(outcome == "stochastic_withdraw"),
            "timeout": int(outcome == "timeout"),
            "turns": model.current_turn,
            "final_gap": round(model.current_gap(), 10),
        })
    key = f"{analysis}|{setting}|mode={mode}|{cc}-{gc}|med={int(mediator)}"
    summary = {
        "analysis": analysis,
        "setting": setting,
        "profile_mode": mode,
        "claimant_context": cc,
        "grantor_context": gc,
        "mediator": mediator,
        "n": n,
        "seed_range": [seed_start, seed_start+n-1],
        "communication_tolerance": TOLERANCE,
        "outcomes": counts,
        "rates": {k: round(v/n, 6) for k, v in counts.items()},
        "rates_ci": {k: _wilson(v, n) for k, v in counts.items()},
        "mean_turns": round(statistics.fmean(turns), 3),
        "median_turns": round(statistics.median(turns), 3),
        "mean_final_gap": round(statistics.fmean(gaps), 5),
        "threshold_cause_by_role": by_role,
        "threshold_cause_by_context": by_context,
        "action_overrides": overrides or {},
        "hc_harden_directness_multiplier": hc_directness,
        "lc_harden_directness_multiplier": lc_directness,
    }
    return key, summary, records


def _execute(jobs, workers):
    if workers <= 1:
        outputs = map(_cell, jobs)
    else:
        executor = ProcessPoolExecutor(max_workers=workers)
        outputs = executor.map(_cell, jobs)
    summaries, records = {}, []
    try:
        for key, summary, recs in outputs:
            summaries[key] = summary
            records.extend(recs)
    finally:
        if workers > 1:
            executor.shutdown()
    return summaries, records


def _write(prefix, title, summaries, records, meta):
    payload = {"metadata": meta, "conditions": summaries}
    Path(prefix + ".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    fields = [
        "analysis", "setting", "profile_mode", "seed", "claimant_context", "grantor_context",
        "mediator", "outcome", "agreement", "threshold_deadlock", "stochastic_withdraw",
        "timeout", "turns", "final_gap",
    ]
    with Path(prefix + "_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(records)
    lines = [
        f"# {title}", "",
        "**Pre-specified development-stage analysis. Not final confirmatory manuscript results.**", "",
        "## Provenance", "",
        f"- Git branch: `{meta.get('branch')}`",
        f"- HEAD at run start: `{meta.get('commit')}`",
        f"- Model git-blob hash: `{meta['model_blob_hash']}`",
        f"- N per cell: {meta['n']:,}",
        f"- Common seed range: `{meta['seed_start']}`–`{meta['seed_end']}`",
        f"- Communication tolerance: {TOLERANCE:.2f}",
        f"- Total simulations: {meta['total_simulations']:,}", "",
        "## Cell summaries", "",
        "| setting | mode | claimant | grantor | mediator | agreement | threshold | withdrawal | timeout |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in summaries.values():
        o=s["outcomes"]
        lines.append(
            f"| {s['setting']} | {s['profile_mode']} | {s['claimant_context']} | {s['grantor_context']} | "
            f"{'on' if s['mediator'] else 'off'} | {o['agreement']} ({100*s['rates']['agreement']:.1f}%) | "
            f"{o['threshold_deadlock']} ({100*s['rates']['threshold_deadlock']:.1f}%) | "
            f"{o['stochastic_withdraw']} ({100*s['rates']['stochastic_withdraw']:.1f}%) | {o['timeout']} |"
        )
    lines += ["", "Run-level seed-tagged outcomes are stored in the CSV for paired/common-seed contrasts."]
    Path(prefix + ".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _meta(n, seed_start, total):
    return {
        "branch": _git_text("branch", "--show-current"),
        "commit": _git_text("rev-parse", "HEAD"),
        "model_blob_hash": _git_blob_hash(Path("sim_2_stochastic_actions.py")),
        "n": n,
        "seed_start": seed_start,
        "seed_end": seed_start+n-1,
        "communication_tolerance": TOLERANCE,
        "total_simulations": total,
    }


def run_component(n, seed_start, workers, num_turns, issue_value, prefix):
    jobs = [
        ("component_ablation", mode, mode, cc, gc, med, n, seed_start, num_turns, issue_value,
         None, 0.20, 0.15)
        for mode in COMPONENT_MODES for cc, gc in DYADS for med in (False, True)
    ]
    s, r = _execute(jobs, workers)
    _write(prefix, "Component ablation: add-one-back and leave-one-out", s, r,
           _meta(n, seed_start, len(jobs)*n))
    return s


def withdrawal_settings():
    p = DEFAULT_ACTION_PARAMS
    settings = []
    settings.append(("withdraw_intercept_minus_ln2", {"withdraw_intercept": p["withdraw_intercept"] - math.log(2)}))
    settings.append(("withdraw_intercept_plus_ln2", {"withdraw_intercept": p["withdraw_intercept"] + math.log(2)}))
    for name in ("withdraw_frustration", "withdraw_face", "withdraw_stall", "withdraw_trust"):
        settings.append((f"{name}_0.5x", {name: p[name] * 0.5}))
        settings.append((f"{name}_1.5x", {name: p[name] * 1.5}))
    return settings


def run_withdrawal(n, seed_start, workers, num_turns, issue_value, prefix):
    settings = withdrawal_settings()
    jobs = [
        ("withdrawal_robustness", setting, mode, cc, gc, med, n, seed_start, num_turns, issue_value,
         overrides, 0.20, 0.15)
        for setting, overrides in settings for mode in ANCHORS
        for cc, gc in DYADS for med in (False, True)
    ]
    s, r = _execute(jobs, workers)
    meta = _meta(n, seed_start, len(jobs)*n)
    meta["settings"] = [{"name": name, "override": override} for name, override in settings]
    _write(prefix, "Withdrawal-parameter robustness", s, r, meta)
    return s


def run_hardening(n, seed_start, workers, num_turns, issue_value, prefix):
    jobs = [
        ("hardening_residual", "equalized_0.175", mode, cc, gc, med, n, seed_start, num_turns, issue_value,
         None, 0.175, 0.175)
        for mode in ANCHORS for cc, gc in DYADS for med in (False, True)
    ]
    s, r = _execute(jobs, workers)
    meta = _meta(n, seed_start, len(jobs)*n)
    meta["hc_harden_directness_multiplier"] = 0.175
    meta["lc_harden_directness_multiplier"] = 0.175
    _write(prefix, "Hardening-directness residual robustness", s, r, meta)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis", choices=["component", "withdrawal", "hardening", "all"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed-start", type=int, default=46000000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--num-turns", type=int, default=100)
    ap.add_argument("--issue-value", type=float, default=100.0)
    args = ap.parse_args()
    if args.analysis in ("component", "all"):
        run_component(args.n,args.seed_start,args.workers,args.num_turns,args.issue_value,"component_ablation_results")
        print(f"Component ablation complete: {len(COMPONENT_MODES)*len(DYADS)*2*args.n:,} simulations")
    if args.analysis in ("withdrawal", "all"):
        run_withdrawal(args.n,args.seed_start,args.workers,args.num_turns,args.issue_value,"withdrawal_robustness_results")
        print(f"Withdrawal robustness complete: {len(withdrawal_settings())*len(ANCHORS)*len(DYADS)*2*args.n:,} simulations")
    if args.analysis in ("hardening", "all"):
        run_hardening(args.n,args.seed_start,args.workers,args.num_turns,args.issue_value,"hardening_residual_results")
        print(f"Hardening residual complete: {len(ANCHORS)*len(DYADS)*2*args.n:,} simulations")

if __name__ == "__main__":
    main()
