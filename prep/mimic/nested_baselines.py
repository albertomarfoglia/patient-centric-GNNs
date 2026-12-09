"""Step 9: Random Forest and Logistic Regression on the nested-selection folds.

For each (task, subsample, fold) of exp-1k-nested: the features of the fold's filtered cohort
(as nested_selection.tabular), RF and LR configured as in utils/tabular.py, fitted on train(k)
(no validation fold, as in the tabular pipeline) and evaluated on test(k). Patients without any
selected event get the training prevalence. RF predictions do not depend on n_jobs (fixed
random_state); LR (lbfgs, binary) does not use it.
Output: exp-1k-nested/<task>/meds/<s>/fold<k>/{rf,lr}/{y_index,y_true,y_prob}.npy

    python prep/mimic/nested_baselines.py --task readmission_30d
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nested_selection import GNN_FOLDS, SRC, tabular
from paths import enter_data_root, sample_size

MODELS = {
    "rf": lambda: RandomForestClassifier(n_estimators=500, max_depth=10, random_state=42, n_jobs=4),
    "lr": lambda: Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(solver="lbfgs", max_iter=5000, class_weight="balanced",
                                          random_state=42, n_jobs=4)),
    ]),
}


def run_fold(task, s, k, n, root="exp-1k-nested"):
    fdir = Path(root) / task / "meds" / str(s) / f"fold{k}"
    assert (fdir / "done").exists(), fdir
    if all((fdir / m / "done").exists() for m in MODELS):
        return
    folds = json.loads((GNN_FOLDS / task / f"n{n}_s{s}_10fold_seed77.json").read_text())["folds"][k]
    tr, te = (np.asarray(folds[x]) for x in ("train", "test"))
    y = np.asarray(joblib.load(f"{SRC}/{task}/labels/outcomes_meds_TS_{n}_{s}.joblib")).astype(int)
    events = pl.read_parquet(f"{fdir}/MEDS_cohort/data/**/*.parquet")
    present = set(events["subject_id"].unique().to_list())
    Xf = tabular(events, n)
    trk = np.array([i for i in tr if i in present])
    te_in = np.array([i in present for i in te])
    prev = float(y[tr].mean())
    for name, factory in MODELS.items():
        out = fdir / name
        if (out / "done").exists():
            continue
        m = factory()
        m.fit(Xf.loc[trk], y[trk])
        p = np.full(len(te), prev)
        if te_in.any():
            p[te_in] = m.predict_proba(Xf.loc[te[te_in]])[:, 1]
        out.mkdir(exist_ok=True)
        np.save(out / "y_index.npy", te); np.save(out / "y_true.npy", y[te]); np.save(out / "y_prob.npy", np.c_[1 - p, p])
        (out / "done").touch()
    print(f"{task} s{s} fold{k}: rf, lr done", flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--task", required=True)
    a.add_argument("--n", type=int, help="patients per subsample (default: from prep/mimic/cohorts)")
    a = a.parse_args()
    a.n = a.n or sample_size(a.task)
    enter_data_root()
    for s in range(5):
        for k in range(10):
            run_fold(a.task, s, k, a.n)


if __name__ == "__main__":
    main()
