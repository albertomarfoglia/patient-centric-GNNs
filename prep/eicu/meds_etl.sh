#!/usr/bin/env bash
# eICU -> MEDS with the eICU-MEDS extraction pipeline (round-trip fidelity and scalability, Table 2;
# environment: environments/meds-etl.txt).
# Writes <data>/MEDS_cohort (data directory: $EICU_DATA, default <repo>/data/eicu).
# PhysioNet credentials are read from the environment:
#   DATASET_DOWNLOAD_USERNAME=... DATASET_DOWNLOAD_PASSWORD=... bash prep/eicu/meds_etl.sh [True|False]
# The argument says whether to download the raw data (default False: raw files already in place).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${EICU_DATA:-$REPO/data/eicu}
DO_DOWNLOAD=${1:-False}
mkdir -p "$DATA"
export HYDRA_FULL_ERROR=1 N_WORKERS=${N_WORKERS:-6}
MEDS_extract-eICU root_output_dir="$DATA/MEDS_cohort" do_download="$DO_DOWNLOAD"
echo "MEDS dataset written to $DATA/MEDS_cohort"
