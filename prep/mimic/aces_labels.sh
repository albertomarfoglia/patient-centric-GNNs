#!/usr/bin/env bash
# Step 2: task labels with ACES, one cohort per task definition in prep/mimic/tasks/
# (environment: environments/prep.txt). Writes <data>/MEDS_cohort/labels/<task>/.
#   bash prep/mimic/aces_labels.sh [TASK ...]        # default: every task in prep/mimic/tasks/
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${MIMIC_DATA:-$REPO/data/mimic}
TASKS_DIR=$REPO/prep/mimic/tasks
export HYDRA_FULL_ERROR=1
cd "$DATA"
tasks=("$@"); [ ${#tasks[@]} -eq 0 ] && tasks=($(ls "$TASKS_DIR" | sed 's/\.yaml$//'))
for t in "${tasks[@]}"; do
  if [ -f "MEDS_cohort/labels/$t/.done" ]; then echo "skip $t (done)"; continue; fi
  echo "ACES: $t"
  aces-cli config_path="$TASKS_DIR/$t.yaml" cohort_name="$t" cohort_dir=MEDS_cohort/labels \
    data=sharded data.standard=meds data.root=MEDS_cohort/data \
    data.shard=$(expand_shards train/292 tuning/37 held_out/37) -m
  touch "MEDS_cohort/labels/$t/.done"
done
