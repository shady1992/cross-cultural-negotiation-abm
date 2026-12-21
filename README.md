# Agent-Based Modeling of Cross-Cultural Negotiation

Research code accompanying the manuscript **Agent-Based Modeling of Communication Mismatch, Relational Dynamics, and Mediation in Cross-Cultural Negotiation**, by Islam Kachkach and Shady Salama.

## Overview

This Python/Mesa model examines how receiver-relative communication mismatch affects bilateral negotiation. It distinguishes high-context (HC) and low-context (LC) communication profiles from bargaining roles (claimant and grantor). The model represents evolving trust, frustration, and face loss; stochastic bargaining actions (concede, maintain, harden, and withdraw); and optional process-oriented mediation.

The simulation supports comparisons between matched- and cross-context dyads, full-profile and communication-focused specifications, and conditions with and without mediation. Component ablation and sensitivity analyses examine the robustness of the modeled mechanisms. The model is an explanatory simulation, not an empirically calibrated prediction of individual or national negotiation outcomes.

## Repository contents

| File | Purpose |
|---|---|
| `sim_2_stochastic_actions.py` | Mesa negotiation model, agents, communication, relational states, mediation, and stochastic decisions |
| `run_ablation_sensitivity.py` | Factorial experiments across communication tolerances, dyad orientations, model specifications, and mediation conditions |
| `run_final_cycle.py` | Component add-back/removal analyses, withdrawal-parameter sensitivity, and hardening-directness robustness |
| `summarize_final_cycle.py` | Generates Markdown diagnostic tables using result JSON files |
| `requirements.txt` | Required Python packages |
| `CITATION.cff` | Software citation metadata |
| `_final_cycle_anchor_preservation.json` | Archived 16-condition reference outcomes |
| `component_ablation_results.json` | Archived 96-condition component-analysis outcomes |
| `withdrawal_robustness_results.json` | Archived 160-condition withdrawal-sensitivity outcomes |
| `hardening_residual_results.json` | Archived 16-condition hardening-robustness outcomes |

## Installation

Python 3.10 or later is required by the source syntax. The manuscript reports secondary-outcome verification using Mesa 2.4.0; the model uses the Mesa 2.x Agent API.

Run these commands from the repository root:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows (PowerShell alternative): .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Other than Mesa, exact dependency versions from the authors' original experiments were not supplied with this source snapshot. Record the original environment versions before releasing a fully frozen replication bundle.

## Running the experiments

### Quick check

```bash
python run_ablation_sensitivity.py --n 2 --workers 1 --tolerances 0.20 --output-prefix smoke_test
```

This runs 32 simulations, writes JSON and Markdown results, and is not the paper's experiment.

### Primary factorial experiment

```bash
python run_ablation_sensitivity.py --n 1000 --seed-start 46000000 --num-turns 100 --issue-value 100 --tolerances 0.10 0.20 0.30 0.40 --workers 4
```

Two specifications × four tolerance values × four dyads × two mediation conditions × 1,000 replications = 64,000 simulations. The output contains condition-level outcome counts and rates, Wilson intervals, duration summaries, and final offer gaps.

### Mechanism and robustness analyses

Each command uses the reference communication tolerance (0.20), the same development seed range, and 1,000 replications per condition.

```bash
python run_final_cycle.py component --n 1000 --seed-start 46000000 --workers 4
python run_final_cycle.py withdrawal --n 1000 --seed-start 46000000 --workers 4
python run_final_cycle.py hardening --n 1000 --seed-start 46000000 --workers 4
```

These produce `component_ablation_results`, `withdrawal_robustness_results`, and `hardening_residual_results` outputs (JSON, Markdown, and run-level CSV). The experiments use 96,000, 160,000, and 16,000 simulations respectively.

### Neutral-mismatch control

```bash
python run_ablation_sensitivity.py --n 1000 --seed-start 46000000 --tolerances 1.00 --profile-modes communication_only --workers 4 --output-prefix neutral_mismatch_control
```

This evaluates the eight control conditions (8,000 simulations), with communication mismatch penalties disabled while retaining communication profiles.

### Independent reference replication

```bash
python run_ablation_sensitivity.py --n 10000 --seed-start 48000000 --tolerances 0.20 --workers 4 --output-prefix independent_reference_replication
```

This evaluates all 16 reference conditions with a separate seed range (160,000 simulations).

### Summary tables

The summary script uses these four archived JSON inputs, included in the repository root:

- `_final_cycle_anchor_preservation.json`
- `component_ablation_results.json`
- `withdrawal_robustness_results.json`
- `hardening_residual_results.json`

To summarize the included archived results without rerunning any simulations, run:

```bash
python summarize_final_cycle.py
```

If you need to regenerate the reference cells rather than use the supplied anchor archive, run the following commands (in a separate working copy to preserve the original archived files):

```bash
python run_ablation_sensitivity.py --n 1000 --seed-start 46000000 --tolerances 0.20 --workers 4 --output-prefix _final_cycle_anchor_preservation
python summarize_final_cycle.py
```

The output is `FINAL_CYCLE_DIAGNOSTICS.md`. A regenerated anchor is not an archived checkpoint or an independent verification of the original archived outcomes; the original summary script contains historical development-stage statements.

## Reproducibility scope

The four provided scripts implement the model and the experiments listed above. This snapshot includes four archived condition-level JSON files for the reference, component, withdrawal-sensitivity, and hardening analyses. Their model blob hashes match the included simulation model; all 16 archived reference outcome counts also match the corresponding component-analysis anchor counts. It does not include the original primary tolerance-sweep archive, independent replication archive, run-level CSV archives, the separate secondary-outcome/trajectory processing scripts, the experiment plan documents, or figure-generation scripts. It should not be described as a complete replication package for every table and figure until those materials and the original environment information have been added and verified.

The default development seed range is 46,000,000–46,000,999; the independent reference replication uses 48,000,000–48,009,999. The runners record metadata and, where available, the Git commit and model blob hash. Use identical seeds when comparing corresponding conditions. Adjust `--workers` to match available CPU resources; use 1 for sequential execution.

## Citation

If you use this code in research, please cite the accompanying manuscript and the specific repository version used. The `CITATION.cff` file provides citation metadata for the software.

The manuscript is not represented as already published. Add the final article DOI when available, and create a versioned repository release after the code and documentation have been verified.

## Authors

- Islam Kachkach — Kyoto Sangyo University, Japan
- Shady Salama — Ritsumeikan University, Japan
