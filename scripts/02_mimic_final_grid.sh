#!/usr/bin/env bash
# MIMIC-IV final grid: RGCN2+Lit on the non-nested graphs of scripts/01_mimic_cohorts.sh, 11 tasks
# x 5 subsamples x {Base, Partial} x {entire, top10} + {Full} x {top10} (275 runs of 10 folds).
# Used for the rows without selection ("Entire") and for the computational cost (duration,
# emissions, inference time). Finished runs are skipped; the scheduler places runs on GPUS.
#   GPUS=0,1 bash scripts/02_mimic_final_grid.sh
source "$(dirname "$0")/env.sh"
cd "$REPO"
step "final grid on GPUs $GPUS"
$PY_GNN -m pcgnn run experiments/mimic_final.yaml --gpus "$GPUS" --retry-failed
$PY_GNN -m pcgnn status experiments/mimic_final.yaml
