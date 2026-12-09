#!/usr/bin/env bash
# Table 2: round-trip fidelity (5 samples of 100 patients per dataset) and conversion scalability.
# Needs the MEDS datasets: NEUROVASC (scripts/05_neurovasc.sh), MIMIC-IV (scripts/01_mimic_cohorts.sh),
# eICU and NWICU (prep/eicu/meds_etl.sh, prep/nwicu/meds_etl.sh; credentialed access).
#   bash scripts/06_round_trip.sh [DATASET ...]        # default: NEUROVASC MIMIC eICU NWICU
# The published values were obtained with meds2rdf commit 86e39ff (PY_TABLE2); with
# PY_TABLE2 pointing to a meds2rdf v2.0.0 environment, use TAG=2.0.0.
source "$(dirname "$0")/env.sh"
cd "$REPO"
R=prep/round_trip/round_trip.py
TAG=${TAG:-86e39ff}
ds=("$@"); [ ${#ds[@]} -eq 0 ] && ds=(NEUROVASC MIMIC eICU NWICU)

step "samples"
$PY_TABLE2 $R sample --datasets "${ds[@]}"
step "conversion and fidelity (tag $TAG)"
$PY_TABLE2 $R evaluate --datasets "${ds[@]}" --tag "$TAG"
$PY_TABLE2 $R table --tag "$TAG"
step "scalability (complete datasets; times depend on the machine)"
$PY_TABLE2 $R scalability --datasets "${ds[@]}"
step "done"
