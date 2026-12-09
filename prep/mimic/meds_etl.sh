#!/usr/bin/env bash
# Step 1: MIMIC-IV -> MEDS with the MIMIC_IV_MEDS extraction pipeline (environment: environments/meds-etl.txt).
# Writes the MEDS dataset to <data>/MEDS_cohort (data directory: $MIMIC_DATA, default <repo>/data/mimic).
# PhysioNet credentials (credentialed access to MIMIC-IV) are read from the environment:
#   DATASET_DOWNLOAD_USERNAME=... DATASET_DOWNLOAD_PASSWORD=... bash prep/mimic/meds_etl.sh [True|False]
# The argument says whether to download the raw data (default False: raw files already in place).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${MIMIC_DATA:-$REPO/data/mimic}
DO_DOWNLOAD=${1:-False}
mkdir -p "$DATA"
export HYDRA_FULL_ERROR=1 N_WORKERS=${N_WORKERS:-6}
MEDS_extract-MIMIC_IV root_output_dir="$DATA/MEDS_cohort" do_download="$DO_DOWNLOAD"
echo "MEDS dataset written to $DATA/MEDS_cohort"
