#!/usr/bin/env bash
# MIMIC-IV, nested SHAP selection (the predictive results of the article), one task at a time:
#   1. selection within each training fold + XGBoost        (prep/mimic/nested_selection.py)
#   2. Random Forest and Logistic Regression                 (prep/mimic/nested_baselines.py)
#   3. MEDS-RDF graphs of the selected events                (prep/mimic/convert_nested.py)
#   4. RGCN2+Lit, fixed random node vectors                  (runs/mimic_nested)
#   5. RGCN2+Lit, learnable code-node vectors (Table S14)    (runs/mimic_nested_learnable_code)
#   6. top-5% threshold, MEDS-RDF-Full (Table S13)           (runs/mimic_nested_q0.95)
# The sensitivity tasks (Table S16) use MEDS-RDF-Full only and skip steps 5-6.
# Needs scripts/01_mimic_cohorts.sh. Every step skips finished folds.
#   CUDA_VISIBLE_DEVICES=0 bash scripts/03_mimic_nested.sh readmission_30d [TASK ...]
#   CUDA_VISIBLE_DEVICES=0 bash scripts/03_mimic_nested.sh all
source "$(dirname "$0")/env.sh"
cd "$REPO"
M=prep/mimic
tasks=("$@")
[ "${tasks[0]:-all}" = all ] && tasks=("${ARTICLE_TASKS[@]}" "${SENSITIVITY_TASKS[@]}")

for T in "${tasks[@]}"; do
  schemas=(base partial full); sens=""
  [[ " ${SENSITIVITY_TASKS[*]} " == *" $T "* ]] && { schemas=(full); sens=1; }
  step "$T: nested selection, XGBoost, RF, LR"
  $PY_PREP $M/nested_selection.py --task "$T"
  $PY_PREP $M/nested_baselines.py --task "$T"
  for S in "${schemas[@]}"; do
    step "$T $S: graphs and RGCN2+Lit"
    $PY_RDF $M/convert_nested.py --task "$T" --mode $S
    $PY_GNN -m pcgnn.nested --task "$T" --schema $S
  done
  [ -n "$sens" ] && continue
  for S in "${schemas[@]}"; do
    step "$T $S: learnable code-node vectors"
    $PY_GNN -m pcgnn.nested --task "$T" --schema $S --embeddings learnable_code
  done
  step "$T: top-5% threshold (MEDS-RDF-Full)"
  $PY_PREP $M/nested_selection.py --task "$T" --quantile 0.95
  $PY_RDF $M/convert_nested.py --task "$T" --mode full --quantile 0.95
  $PY_GNN -m pcgnn.nested --task "$T" --schema full --quantile 0.95
done
step "done"
