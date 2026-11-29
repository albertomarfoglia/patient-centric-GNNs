#!/bin/bash
# Revision 2026-11-29: RGCN on the corrected LOS tasks, all five literal encodings
# (mimic_los_v2_ablation.yaml, 50 runs). Starts after the hospital-LOS top-up of
# subsample 2 ("los_v2 topup: ALLDONE"). 2 workers (GPUs 1,3) under a 26G cap;
# after a memory kill, continue on 1 GPU (16G). Done runs are skipped.
cd /mnt/storage/workspace/patient-centric-GNNs
LOG=/home/ubuntu/workspace/meds-to-owl-examples/MIMIC/exp-1k/logs
PY=/mnt/storage/conda/envs/gnn/bin/python
ts() { echo "[$(date '+%F %T')] $*" | tee -a $LOG/pipeline.log; }

until grep -q "los_v2 topup: ALLDONE" $LOG/pipeline.log; do
  grep -q "los_v2 topup: .*\(failed\|stop\)" $LOG/pipeline.log && { ts "LOS-v2 RGCN: top-up failed, not started"; exit 1; }
  sleep 120
done
GPUS=1,3; cap=26G
for attempt in 1 2 3 4; do
  ts "LOS-v2 RGCN attempt $attempt on GPUs $GPUS (cap $cap)"
  if systemd-run --user --scope -q -p MemoryMax=$cap -p MemorySwapMax=0 \
       $PY -m pcgnn run experiments/mimic_los_v2_ablation.yaml --gpus $GPUS --retry-failed \
       >> $LOG/gnn_los_v2_ablation.log 2>&1; then
    break
  fi
  ts "LOS-v2 RGCN attempt $attempt exited non-zero (memory kill?); next attempt on 1 GPU"
  GPUS=1; cap=16G
done
$PY -m pcgnn status experiments/mimic_los_v2_ablation.yaml >> $LOG/pipeline.log 2>&1
$PY -m pcgnn summarize experiments/mimic_los_v2_ablation.yaml >> $LOG/pipeline.log 2>&1
ts "LOS-v2 RGCN: ALLDONE"
