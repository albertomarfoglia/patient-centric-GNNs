#!/usr/bin/env bash
# NEUROVASC (Suppl. Table S17): synthetic cohort -> MEDS -> MEDS-RDF, RGCN2+Lit with ten seeds
# per schema (first-submission training pipeline, legacy/), tabular baselines on the same folds.
#   CUDA_VISIBLE_DEVICES=0 bash scripts/05_neurovasc.sh
source "$(dirname "$0")/env.sh"
cd "$REPO"
N=prep/neurovasc

step "cohort, labels and MEDS dataset"
$PY_PREP $N/prepare.py source
$PY_PREP $N/prepare.py meds
step "MEDS-RDF Base, Partial, Full (meds2rdf v2.0.0)"
$PY_RDF $N/prepare.py convert

for S in base partial full; do
  step "RGCN2+Lit $S, seeds 0-9"
  $PY_GNN experiments/neurovasc_seeded.py $S 0 1 2 3 4 5 6 7 8 9
done

step "tabular baselines on the RGCN folds"
$PY_GNN $N/tabular_rgcn_folds.py folds
$PY_PREP $N/tabular_rgcn_folds.py baselines
step "done"
