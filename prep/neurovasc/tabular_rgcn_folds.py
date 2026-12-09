"""NEUROVASC tabular baselines (Logistic Regression, Random Forest, XGBoost) on the RGCN test folds.

Run after the RGCN2+Lit runs (experiments/neurovasc_seeded.py), which split the 10,000 patients
with StratifiedKFold(10, shuffle=True, random_state=77) over the graph node order:
  1. `folds`: the ten RGCN test partitions, mapped from graph nodes to MEDS subject ids
     (results/meds/RGCNNet/nv-<schema>-text-s0 and processed_data/nv-<schema>-text; Base, Partial
     and Full must share them) -> <data>/exports/rgcn_folds.json
  2. `baselines`: utils.tabular.run_tabulars_models unchanged (features, models, hyperparameters),
     with its StratifiedKFold replaced by these folds; each training set is the complement of its
     test fold (the RGCN additionally holds out 1/9 of it for validation, the tabular models do
     not) -> <data>/exports/metrics_10000_rgcnfolds/

    python prep/neurovasc/tabular_rgcn_folds.py [folds|baselines|all]
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = Path(os.environ.get("NEUROVASC_DATA", REPO / "data" / "neurovasc")).resolve()
LABELS = DATA / "exports/labels/outcomes_meds_TS_10000.joblib"
FOLDS_JSON = DATA / "exports/rgcn_folds.json"
RESULT_DIR = DATA / "exports/metrics_10000_rgcnfolds"
N_FOLDS = 10


def export_folds():
    import pandas as pd

    labels = np.array(joblib.load(LABELS))
    folds = {}
    for schema in ("base", "partial", "full"):
        ent = pd.read_csv(REPO / f"processed_data/nv-{schema}-text/meds_TS_entities_10000.tsv",
                          sep="\t", header=None, index_col=0)[1]
        vf = []
        for k in range(N_FOLDS):
            d = REPO / f"results/meds/RGCNNet/nv-{schema}-text-s0/0/{k}"
            node_idx = np.load(d / "y_index.npy").ravel()
            sid = np.array([int(ent[i].rsplit("/", 1)[1]) for i in node_idx])
            assert (labels[sid] == np.load(d / "y_true.npy")).all(), f"label mismatch {schema} fold {k}"
            vf.append(sorted(sid.tolist()))
        folds[schema] = vf
    assert folds["base"] == folds["partial"] == folds["full"], "schemas use different folds"
    test_folds = folds["base"]
    assert sorted(i for f in test_folds for i in f) == list(range(len(labels))), "not a partition"
    FOLDS_JSON.write_text(json.dumps({
        "description": "RGCN 10-fold test partitions on NEUROVASC (MEDS subject ids); "
                       "StratifiedKFold(10, shuffle=True, random_state=77) over the graph node order.",
        "n_subjects": len(labels), "test_folds": test_folds}))
    print(f"wrote {FOLDS_JSON}: sizes {[len(f) for f in test_folds]}")


def baselines():
    test_folds = json.loads(FOLDS_JSON.read_text())["test_folds"]
    os.chdir(DATA)
    sys.path.insert(0, str(HERE))
    import utils.tabular as T

    class PredefinedFolds:
        """Drop-in replacement for StratifiedKFold yielding the RGCN test folds
        (row i of X is MEDS subject i: X is sorted by subject_id, ids are 0..9999)."""

        def __init__(self, *args, **kwargs):
            pass

        def split(self, X, y=None):
            n = len(X)
            assert n == sum(len(f) for f in test_folds), "X size does not match the folds"
            for f in test_folds:
                test = np.array(f)
                yield np.setdiff1d(np.arange(n), test), test

    T.StratifiedKFold = PredefinedFolds
    if RESULT_DIR.exists():  # the metric files are written in append mode
        shutil.rmtree(RESULT_DIR)
    T.run_tabulars_models(meds_root=str(DATA / "MEDS_cohort"), classes=["BackHome", "Rehab", "Death"],
                          outcomes_path=str(LABELS), result_dir=str(RESULT_DIR))
    for m in ("lr", "rf", "xgboost"):
        for k, f in enumerate(test_folds):
            saved = np.load(RESULT_DIR / m / str(k) / "y_index.npy").ravel()
            assert sorted(saved.tolist()) == f, f"{m} fold {k} differs from the RGCN fold"
    print(f"OK: results in {RESULT_DIR}; all folds identical to the RGCN folds.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", nargs="?", default="all", choices=["folds", "baselines", "all"])
    a = p.parse_args()
    if a.step in ("folds", "all"):
        export_folds()
    if a.step in ("baselines", "all"):
        baselines()


if __name__ == "__main__":
    main()
