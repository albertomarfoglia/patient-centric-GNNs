#!/bin/bash
# Final MIMIC-IV grid (experiments/mimic_final.yaml, 275 runs), 2026-11-29.
# Memory is the limit (31 GB): a top10 worker peaks at ~10 GB, an entire worker at
# 12-22 GB, and the 30d post-discharge entire graphs need up to 27 GB alone.
#   track top10  (GPU 1, cap 16G): the 165 top10 runs
#   track entire (GPU 2, cap 21G): the 100 entire runs except 30d post-discharge
#   phase large  (GPU 2, cap MemAvailable-3 <= 27G): the 10 30d post-discharge
#                entire runs, after both tracks have finished
# Usage: run_final_grid.sh top10 | entire     (one tmux session each)
# Done runs are skipped; interrupted ones are resumed (--retry-failed).
cd /mnt/storage/workspace/patient-centric-GNNs
SPEC=experiments/mimic_final.yaml
LOG=/home/ubuntu/workspace/meds-to-owl-examples/MIMIC/exp-1k/logs
PY=/mnt/storage/conda/envs/gnn/bin/python
TOP10='__top10__'
SMALL='^(?!post_hospital_discharge_mortality_30d__).*__entire__'
LARGE='^post_hospital_discharge_mortality_30d__.*__entire__'
ts() { echo "[$(date '+%F %T')] $*" | tee -a $LOG/pipeline.log; }
left() { $PY -m pcgnn run $SPEC --filter "$1" --dry-run --retry-failed 2>/dev/null | grep -cE '__s[0-9]+$'; }
run_phase() {  # name regex gpu cap
  for attempt in 1 2 3 4; do
    n=$(left "$2"); [ "${n:-1}" -eq 0 ] && { ts "final-$1: done"; return 0; }
    ts "final-$1 attempt $attempt on GPU $3, cap $4 ($n runs left)"
    systemd-run --user --scope -q -p MemoryMax=$4 -p MemorySwapMax=0 \
      $PY -m pcgnn run $SPEC --filter "$2" --gpus $3 --retry-failed >> $LOG/gnn_final_$1.log 2>&1 && continue
    ts "final-$1 attempt $attempt exited non-zero (memory kill?)"
  done
  n=$(left "$2"); [ "${n:-1}" -eq 0 ] || ts "final-$1: $n runs still not done"
}

case "$1" in
  top10)
    run_phase top10 "$TOP10" 1 16G
    ts "final-top10: ALLDONE" ;;
  entire)
    run_phase entire "$SMALL" 2 21G
    until grep -q "final-top10: ALLDONE" $LOG/pipeline.log; do sleep 120; done
    avail_gb=$(( $(grep MemAvailable /proc/meminfo | awk '{print $2}') / 1048576 ))
    cap=$(( avail_gb - 3 )); [ $cap -gt 27 ] && cap=27
    run_phase large "$LARGE" 2 ${cap}G
    $PY -m pcgnn status $SPEC >> $LOG/pipeline.log 2>&1
    $PY -m pcgnn summarize $SPEC >> $LOG/pipeline.log 2>&1
    ts "final-grid: ALLDONE" ;;
  *) echo "usage: $0 top10|entire"; exit 2 ;;
esac
