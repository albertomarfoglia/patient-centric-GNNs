#!/usr/bin/env bash
# Tables and numbers of the article and the Supplement, from the outputs of scripts 01-06.
# Writes paper/output/ (tables/*.tex, numbers.json, nested_results.csv, label_proximity/, shacl/).
#   bash scripts/07_paper.sh
source "$(dirname "$0")/env.sh"
cd "$REPO"
step "main and Supplement tables (MIMIC-IV, NEUROVASC)"
$PY_GNN paper/build_tables.py
step "nested results, threshold confirmation (S13), learnable code vectors (S14)"
$PY_GNN paper/nested_summary.py
$PY_GNN paper/supp_threshold.py
$PY_GNN paper/supp_learnable.py
step "label-proximity audit (S15-S16)"
$PY_GNN paper/label_proximity.py
step "SHACL versus round trip (S7)"
$PY_RDF paper/shacl_check.py A --tag 2.0.0
$PY_RDF paper/shacl_check.py B --tag 2.0.0
step "done"
