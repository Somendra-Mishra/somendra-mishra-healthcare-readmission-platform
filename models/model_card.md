# Model Card — CareBridge Readmission Risk Model

## What this model is
A logistic-regression / tree-ensemble classifier that estimates the
probability of an unplanned 30-day readmission for an adult inpatient
discharge at Meridian General Hospital.

## What it is not
- **Not a clinical diagnostic tool.** It does not diagnose, triage, or
  determine discharge. A clinician makes every decision.
- **Not validated on real patients.** All data is synthetic.
- **Not a rationing tool.** It must not be used to deny care or coverage.

## Intended use
Prioritising which discharged patients a transition-of-care team calls
first. Output is a probability, paired with the top contributing factors,
for a human to interpret.

## Training data
- 12,088 index discharges from a synthetic cohort
- 51 candidate features
- Positive rate: 0.1273
- Patient-grouped cross-validation (no patient in two folds)

## Performance (held-out test set)
- ROC-AUC: 0.7618
- PR-AUC: 0.3511 (baseline = positive rate)
- Recall at tuned threshold: 0.5584
- Precision at tuned threshold: 0.3044

## Fairness
- age_band: max actual-rate gap 2.61 pp, max recall gap 0.11
- gender: max actual-rate gap 4.04 pp, max recall gap 0.07
- insurance_type: max actual-rate gap 11.15 pp, max recall gap 0.217

Group differences are descriptive. They require investigation, not
automatic acceptance or rejection.

## Known limitations
- Synthetic data cannot reproduce real coding practices or case mix.
- The model has no causal claim: a feature associated with readmission
  may not cause it, and intervening on it may not help.
- Lab features are aggregated per encounter, losing within-stay dynamics.
- Performance degrades as practice patterns drift; monitoring is required.

## Leakage control
Post-outcome columns are excluded by construction and asserted by tests:
`readmission_diagnosis`, `post_discharge_call_completed`, `case_manager_assigned_after_readmission`
