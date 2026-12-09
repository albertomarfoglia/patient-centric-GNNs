"""Step 7: SHAP selection nested in each training fold, with the XGBoost baseline.

For each (task, subsample s, test fold k) of the shared fold files (folds/, python -m pcgnn folds):
  1. XGBoost fitted on train(k) with early stopping on val(k);
  2. SHAP on train(k) + val(k) only; codes in the top 10% by mean |SHAP| kept (--quantile);
  3. the subsample's events filtered to the kept codes; the filtered MEDS cohort is written for
     the RDF conversion (convert_nested.py);
  4. XGBoost refitted on the features of the filtered events and evaluated on test(k);
  5. reference XGBoost on the non-nested top-10% cohort, if it exists (xgb_current/).
Patients with no event left get the training prevalence of fold k as probability (same rule for
RF/LR and the RGCN); their ids are saved in dropped.json.
Output: exp-1k-nested[-<q>]/<task>/meds/<s>/fold<k>/{features_<q>.npy, MEDS_cohort/, xgb/, dropped.json, done}.

    python prep/mimic/nested_selection.py --task readmission_30d [--quantile 0.9] [--subsamples ...] [--folds ...]
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl
import shap
from xgboost import XGBClassifier

from paths import FOLDS, enter_data_root, sample_size
from pipeline_steps import init_dirs
from utils.preprocessing import PREFIX_MAP, create_meds_cohort, process_codes
from utils.shap_explainer import clean_xgb_feature_name, save_top_shap_features_per_class
from utils.tabular import build_features

GNN_FOLDS = FOLDS
QUANTILE = 0.9   # default; --quantile overrides (0.95 / 0.85 / 0.7 = top 5 / 15 / 30%)
SRC, OUT = "exp-1k", "exp-1k-nested"


def xgb():
    # identical to utils/tabular.py run_tabulars_models, binary case
    # n_jobs: 4 threads instead of all cores. Three lanes run in parallel on 16 cores; with all cores per fit,
    # XGBoost oversubscribes the CPU (34-45 s per fit vs 2-3 s). Predictions are identical for any thread
    # count (verified 2026-12-01: n_jobs 1, 2, 4 and -1 give max |difference| 0).
    return XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         random_state=42, n_jobs=int(os.environ.get("NESTED_XGB_THREADS", "4")),
                         objective="binary:logistic", eval_metric="logloss", early_stopping_rounds=20)


def tabular(events: pl.DataFrame, n: int) -> pd.DataFrame:
    """Tabular features as in run_tabulars_models, one row per subject 0..n-1 (missing -> NaN)."""
    df = build_features(events)
    x = df.sort("subject_id").to_pandas().select_dtypes(exclude=["datetime64[ns]"])
    x = pd.get_dummies(x).set_index("subject_id").reindex(range(n))
    # Columns sorted by name: the pivot in build_features orders columns by group_by output, which is
    # not deterministic, and XGBoost's column subsampling depends on the column order.
    return x[sorted(x.columns)].astype(float)


def out_root(q: float) -> str:
    return OUT if q == 0.9 else f"{OUT}-{q}"


def clean_codes(col: pl.Expr) -> pl.Expr:
    """Vectorised utils.shap_explainer.clean_xgb_feature_name (verified identical on a 10% fold)."""
    return col.str.replace_all(r"[\[\]<>]", "").str.replace_all("//", "_").str.strip_chars("_")


def run_fold(task: str, s: int, k: int, n: int, q: float = QUANTILE):
    src = Path(SRC) / task / "meds" / str(s)
    fdir = Path(out_root(q)) / task / "meds" / str(s) / f"fold{k}"
    if (fdir / "done").exists():
        return
    shutil.rmtree(fdir, ignore_errors=True)
    fdir.mkdir(parents=True)
    folds = json.loads((GNN_FOLDS / task / f"n{n}_s{s}_10fold_seed77.json").read_text())["folds"][k]
    tr, va, te = (np.asarray(folds[x]) for x in ("train", "val", "test"))
    y = np.asarray(joblib.load(f"{SRC}/{task}/labels/outcomes_meds_TS_{n}_{s}.joblib")).astype(int)
    X = joblib.load(src / f"metrics_{n}" / "X.joblib")           # label-free features of all patients
    names = joblib.load(src / f"metrics_{n}" / "feature_names.joblib")
    assert len(X) == n

    # 1-2. selection on train(k) + val(k) only
    m = xgb()
    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], verbose=False)
    trv = np.concatenate([tr, va])
    save_top_shap_features_per_class(explainer=shap.TreeExplainer(m), output_dir=fdir, X=X.iloc[trv],
                                     feature_names=names, classes=["TRUE", "FALSE"], quantile=q)
    arr = np.load(fdir / f"features_{q}.npy", allow_pickle=True)

    # 3. filtered cohort (as filter_step)
    outcomes = pl.read_parquet(f"{src}/MEDS_cohort/labels/**/*.parquet").select("subject_id", "prediction_time", "boolean_value")
    events = pl.read_parquet(f"{src}/MEDS_cohort/data/**/*.parquet")
    events = events.filter(clean_codes(pl.col("code")).is_in(list(arr)))
    events = events.join(outcomes, on="subject_id", how="inner")
    mc = fdir / "MEDS_cohort"
    (mc / "metadata").mkdir(parents=True)
    create_meds_cohort(events, orig_dir="MEDS_cohort", output_dir=str(mc), columns=["subject_id", "code", "time", "numeric_value"])
    process_codes(input_parquet=f"{mc}/metadata/codes.parquet", output_dir=f"{mc}/mimic_external_codes", prefix_map=PREFIX_MAP)
    present = set(events["subject_id"].unique().to_list())
    dropped = sorted(set(range(n)) - present)

    # 4. XGBoost on the filtered features
    Xf = tabular(pl.read_parquet(f"{mc}/data/**/*.parquet"), n)
    keep = lambda idx: np.array([i for i in idx if i in present])
    m2 = xgb()
    m2.fit(Xf.loc[keep(tr)], y[keep(tr)], eval_set=[(Xf.loc[keep(va)], y[keep(va)])], verbose=False)
    prev = float(y[tr].mean())
    p = np.full(len(te), prev)
    te_in = np.array([i in present for i in te])
    if te_in.any():
        p[te_in] = m2.predict_proba(Xf.loc[te[te_in]])[:, 1]
    (fdir / "xgb").mkdir()
    np.save(fdir / "xgb/y_index.npy", te); np.save(fdir / "xgb/y_true.npy", y[te])
    np.save(fdir / "xgb/y_prob.npy", np.c_[1 - p, p])
    # 5. reference: XGBoost with the same code on the current (non-nested) top-10% cohort of the subsample,
    #    so that nested and current XGBoost differ only in the selection (the stored pipeline models could not
    #    be refitted exactly from the saved inputs, see DESIGN.md)
    cur = Path(f"exp-1k-{q}/{task}/meds/{s}/MEDS_cohort/data")   # non-nested cohort at this threshold, if built
    if cur.exists():
        Xc = tabular(pl.read_parquet(f"{cur}/**/*.parquet"), n)
        m3 = xgb()
        m3.fit(Xc.loc[tr], y[tr], eval_set=[(Xc.loc[va], y[va])], verbose=False)
        pc = m3.predict_proba(Xc.loc[te])[:, 1]
        (fdir / "xgb_current").mkdir()
        np.save(fdir / "xgb_current/y_index.npy", te); np.save(fdir / "xgb_current/y_true.npy", y[te])
        np.save(fdir / "xgb_current/y_prob.npy", np.c_[1 - pc, pc])
    (fdir / "dropped.json").write_text(json.dumps({"dropped": dropped, "n_selected": int(len(arr)),
                                                   "train_prevalence": prev, "dropped_in_test": int((~te_in).sum())}))
    (fdir / "done").touch()
    print(f"{task} s{s} fold{k}: {len(arr)} features, {len(dropped)} patients without events ({int((~te_in).sum())} in test)", flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--task", required=True)
    a.add_argument("--n", type=int, help="patients per subsample (default: from prep/mimic/cohorts)")
    a.add_argument("--subsamples", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    a.add_argument("--quantile", type=float, default=QUANTILE)
    a = a.parse_args()
    a.n = a.n or sample_size(a.task)
    enter_data_root()
    for s in a.subsamples:
        for k in a.folds:
            run_fold(a.task, s, k, a.n, a.quantile)


if __name__ == "__main__":
    main()
