import json
from pathlib import Path

ANCHOR = json.loads(Path('_final_cycle_anchor_preservation.json').read_text())['conditions']
COMP = json.loads(Path('component_ablation_results.json').read_text())['conditions']
WITH = json.loads(Path('withdrawal_robustness_results.json').read_text())['conditions']
HARD = json.loads(Path('hardening_residual_results.json').read_text())['conditions']


def pct(r, key='agreement'):
    return 100*r['rates'][key]


def find(rows, *, mode, cc, gc, med, setting=None):
    for r in rows.values():
        if r['profile_mode']==mode and r['claimant_context']==cc and r['grantor_context']==gc and bool(r['mediator'])==bool(med):
            if setting is None or r.get('setting')==setting:
                return r
    raise KeyError((mode,cc,gc,med,setting))

lines = [
    '# Final development-cycle diagnostics', '',
    '**Generated automatically from the pre-specified component, withdrawal, and hardening robustness runs.**', '',
    '## Anchor preservation', '',
    'The frozen full and communication-only cells at tolerance 0.20 were rerun before the new analyses. Their exact outcome counts were checked by the updater against the prior frozen checkpoint.', '',
    '## Component decomposition: agreement rates (%)', '',
    '| specification | HC-LC off | HC-LC on | LC-HC off | LC-HC on | HC-HC off | HC-HC on | LC-LC off | LC-LC on |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
]
order = ['full','communication_only'] + [f'comm_add_{x}' for x in ['trust_initialization','concession_initialization','face_pathway','context_mismatch_response','context_signal_response']] + [f'full_without_{x}' for x in ['trust_initialization','concession_initialization','face_pathway','context_mismatch_response','context_signal_response']]
for mode in order:
    vals=[]
    for cc,gc in [('HC','LC'),('LC','HC'),('HC','HC'),('LC','LC')]:
        for med in (False,True):
            vals.append(f"{pct(find(COMP,mode=mode,cc=cc,gc=gc,med=med)):.1f}")
    lines.append('| '+mode+' | '+' | '.join(vals)+' |')

lines += ['', '## Add-one-back / leave-one-out agreement changes (percentage points)', '',
          'Each value is the cell-specific change relative to its own anchor. Add-one-back is relative to `communication_only`; leave-one-out is relative to `full`.', '',
          '| component | direction | HC-LC off | HC-LC on | LC-HC off | LC-HC on | HC-HC off | HC-HC on | LC-LC off | LC-LC on |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
components=['trust_initialization','concession_initialization','face_pathway','context_mismatch_response','context_signal_response']
for c in components:
    for direction, mode, anchor in [('add-back',f'comm_add_{c}','communication_only'),('leave-one-out',f'full_without_{c}','full')]:
        vals=[]
        for cc,gc in [('HC','LC'),('LC','HC'),('HC','HC'),('LC','LC')]:
            for med in (False,True):
                a=pct(find(COMP,mode=anchor,cc=cc,gc=gc,med=med))
                b=pct(find(COMP,mode=mode,cc=cc,gc=gc,med=med))
                vals.append(f"{b-a:+.1f}")
        lines.append('| '+c+' | '+direction+' | '+' | '.join(vals)+' |')

lines += ['', '## Withdrawal robustness envelope', '',
          'For each anchor/cell, the table gives the minimum and maximum agreement rate and stochastic-withdrawal rate across the ten pre-specified withdrawal-parameter perturbations.', '',
          '| mode | dyad | mediator | agreement range | withdrawal range |',
          '|---|---|---:|---:|---:|']
for mode in ['full','communication_only']:
    for cc,gc in [('HC','LC'),('LC','HC'),('HC','HC'),('LC','LC')]:
        for med in (False,True):
            rs=[r for r in WITH.values() if r['profile_mode']==mode and r['claimant_context']==cc and r['grantor_context']==gc and bool(r['mediator'])==med]
            ar=[pct(r,'agreement') for r in rs]; wr=[pct(r,'stochastic_withdraw') for r in rs]
            lines.append(f"| {mode} | {cc}-{gc} | {'on' if med else 'off'} | {min(ar):.1f}–{max(ar):.1f}% | {min(wr):.1f}–{max(wr):.1f}% |")

lines += ['', '## Tracked hardening-directness residual check', '',
          'Agreement-rate change after setting both HC and LC hardening directness multipliers to 0.175, relative to the preserved anchor cell:', '',
          '| mode | dyad | mediator | baseline | equalized | change (pp) |',
          '|---|---|---:|---:|---:|---:|']
for mode in ['full','communication_only']:
    for cc,gc in [('HC','LC'),('LC','HC'),('HC','HC'),('LC','LC')]:
        for med in (False,True):
            base=pct(find(ANCHOR,mode=mode,cc=cc,gc=gc,med=med))
            eq=pct(find(HARD,mode=mode,cc=cc,gc=gc,med=med,setting='equalized_0.175'))
            lines.append(f"| {mode} | {cc}-{gc} | {'on' if med else 'off'} | {base:.1f}% | {eq:.1f}% | {eq-base:+.1f} |")

lines += ['', '## Interpretation guardrails', '',
          '- Component add-back/leave-one-out disagreement indicates interaction with the remaining bundle; it does not identify the interacting partner.',
          '- Withdrawal perturbations test robustness to the dominant state-dependent stochastic withdrawal mechanism; they are not empirical calibration.',
          '- The hardening residual is a robustness check, not a sixth theoretical component.',
          '- The reserved 48,000,000–48,009,999 seed range remains unopened for the later confirmatory run.', '']
Path('FINAL_CYCLE_DIAGNOSTICS.md').write_text('\n'.join(lines), encoding='utf-8')
print('Wrote FINAL_CYCLE_DIAGNOSTICS.md')
