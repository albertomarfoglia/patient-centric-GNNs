#!/usr/bin/env bash
# MIMIC-IV, steps 1-6: MEDS dataset, ACES labels, task cohorts, tabular baselines, non-nested
# SHAP selection and graphs (final grid), fold files. Every step skips finished work.
#   bash scripts/01_mimic_cohorts.sh              # needs MIMIC-IV credentials for step 1
#   SKIP_ETL=1 bash scripts/01_mimic_cohorts.sh   # MEDS dataset already in <data>/MEDS_cohort
source "$(dirname "$0")/env.sh"
cd "$REPO"
M=prep/mimic
SENS=$M/cohorts/sensitivity.yaml

if [ -z "${SKIP_ETL:-}" ]; then
  step "1. MIMIC-IV -> MEDS"
  PATH=$(dirname "$PY_ETL"):$PATH bash $M/meds_etl.sh "${DOWNLOAD:-False}"
fi

step "2. ACES labels"
PATH=$(dirname "$PY_PREP"):$PATH bash $M/aces_labels.sh

step "3. task cohorts (5 subsamples per task)"
$PY_PREP $M/sample_cohorts.py
$PY_PREP $M/sample_cohorts.py --config $SENS

step "4. tabular features and baselines on the entire cohorts"
$PY_PREP $M/tabular_models.py
$PY_PREP $M/tabular_models.py --config $SENS

step "5. non-nested SHAP selection (top 10%) and filtered cohorts"
for cfg in $M/cohorts/article.yaml $SENS; do
  $PY_PREP $M/pipeline_steps.py shap   --config $cfg
  $PY_PREP $M/pipeline_steps.py filter --config $cfg
done

# Every subsample must keep all its patients after the filter; topup_cohort.py replaces
# patients without any retained event (exit code 3), after which steps 4-5 are rerun.
step "5b. top-up of subsamples that lost patients in the filter"
for t in "${ARTICLE_TASKS[@]}" ckd_in_diabetics_within_5y_of_kidney_panel_noprior; do
  cfg=$M/cohorts/article.yaml; [[ $t == *_noprior ]] && cfg=$SENS
  for s in 0 1 2 3 4; do
    for round in 1 2 3; do
      rc=0; $PY_PREP $M/topup_cohort.py --config $cfg --task "$t" --subsample $s || rc=$?
      [ $rc = 0 ] && break
      [ $rc = 3 ] || { step "top-up of $t s$s failed (exit $rc)"; exit 1; }
      step "rebuilt $t s$s (round $round): rerun steps 4-5 for it"
      D=${MIMIC_DATA:-$REPO/data/mimic}
      n=$(PYTHONPATH=$M $PY_PREP -c "from paths import sample_size; print(sample_size('$t'))")
      mv "$D/exp-1k/$t/meds/$s/metrics_$n" "$D/exp-1k/$t/meds/$s/metrics_${n}.before_topup_$round"
      mv "$D/exp-1k-0.9/$t/meds/$s" "$D/exp-1k-0.9/$t/meds/$s.before_topup_$round"
      $PY_PREP $M/tabular_models.py --config $cfg
      $PY_PREP $M/pipeline_steps.py shap   --config $cfg
      $PY_PREP $M/pipeline_steps.py filter --config $cfg
    done
  done
done

step "5c. sensitivity check: 30-day mortality without end-of-life codes"
$PY_PREP $M/build_noeol_task.py

step "6. MEDS-RDF graphs of the final grid (meds2rdf v2.0.0)"
$PY_RDF $M/pipeline_steps.py convert --src exp-1k-0.9 --modes base partial full
$PY_RDF $M/pipeline_steps.py convert --src exp-1k     --modes base partial

step "6b. tabular baselines on the top-10% cohorts (cost tables) and CodeCarbon country fix"
$PY_PREP $M/tabular_models.py --exp exp-1k-0.9
$PY_PREP $M/fix_emissions_country.py exp-1k exp-1k-0.9

step "6c. shared cross-validation folds (10 folds, seed 77)"
$PY_GNN -m pcgnn folds experiments/mimic_final.yaml
$PY_GNN -m pcgnn folds experiments/mimic_sensitivity.yaml
step "done"
