#!/usr/bin/env bash
# MIMIC-IV ablation and sensitivity analyses on first-24h in-hospital mortality (nested selection;
# run scripts/03_mimic_nested.sh for this task first):
#   SHAP retention threshold top 30/15/5/1% (MEDS-RDF-Full)  runs/mimic_nested_q{0.7,0.85,0.95,0.99}
#   relative time, no text encoding (Full)                  runs/mimic_nested_variants/{reltime,no_text}
#   3-5 RGCN layers (Full)                                  runs/mimic_nested_variants/layers{3,4,5}
#   B = 4 and 16 bases (Base, Partial, Full)                runs/mimic_nested_variants/bases{4,16}
#   CUDA_VISIBLE_DEVICES=0 bash scripts/04_mimic_ablation.sh
source "$(dirname "$0")/env.sh"
cd "$REPO"
M=prep/mimic
T=$ABLATION_TASK

for Q in 0.7 0.85 0.95 0.99; do
  step "$T: threshold q=$Q"
  $PY_PREP $M/nested_selection.py --task $T --quantile $Q
  $PY_RDF $M/convert_nested.py --task $T --mode full --quantile $Q
  $PY_GNN -m pcgnn.nested --task $T --schema full --quantile $Q
done
for V in reltime no_text layers3 layers4 layers5; do
  step "$T: variant $V"
  $PY_GNN -m pcgnn.nested --task $T --schema full --variant $V
done
for V in bases4 bases16; do
  for S in base partial full; do
    step "$T $S: variant $V"
    $PY_GNN -m pcgnn.nested --task $T --schema $S --variant $V
  done
done
step "done"
