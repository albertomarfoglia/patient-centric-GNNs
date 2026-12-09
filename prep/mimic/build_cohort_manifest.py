"""Cohort manifest: the original MIMIC-IV subject_id of every patient of every stored subsample.

Stored cohorts use regenerated ids 0..n-1 whose order is not reproducible (see sample_cohorts.py);
labels and shared folds index patients by these ids. For each stored id, the original subject is
found by joining the stored labels with the task's ACES labels on (prediction_time,
boolean_value) and, if several subjects match, by the timestamped events copied unchanged from
the raw data; the assignment must be one-to-one.

Output: cohort_manifest/<task>.csv (subsample, subject_id, orig_subject_id, prediction_time,
boolean_value). It contains credentialed MIMIC-IV identifiers: keep it private.

    python prep/mimic/build_cohort_manifest.py [--tasks ...] [--exp exp-1k]
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import polars as pl

from paths import enter_data_root

TASKS = ["first_24_in_hospital_mortality_v2", "first_24_in_icu_mortality_v2", "first_48_in_hospital_mortality_v2",
         "first_48_in_icu_mortality_v2", "post_hospital_discharge_mortality_30d", "post_hospital_discharge_mortality_1y",
         "first_48_in_hospital_los_v2", "first_48_in_icu_los_v2", "readmission_30d",
         "ckd_in_diabetics_within_5y_of_kidney_panel", "myocardial_infarction_1-5y_phenotyping",
         "post_hospital_discharge_mortality_30d_noeol", "ckd_in_diabetics_within_5y_of_kidney_panel_noprior"]


def aces_labels(task: str) -> pl.DataFrame:
    p = Path(f"MEDS_cohort/labels/{task}")
    if not p.exists() and task.endswith("_noeol"):   # derived task: same cohort as the parent task
        p = Path(f"MEDS_cohort/labels/{task.removesuffix('_noeol')}")
    return pl.read_parquet(f"{p}/**/*.parquet").select(
        pl.col("subject_id").alias("orig_subject_id"), "prediction_time", pl.col("boolean_value").cast(pl.Int8))


def resolve(task, s, cand: pl.DataFrame, cohort_dir: Path, events: pl.LazyFrame) -> dict[int, int]:
    """cand: ambiguous rows (subject_id, orig_subject_id). Returns stored id -> original id."""
    stored = (pl.read_parquet(f"{cohort_dir}/data/**/*.parquet")
              .filter(pl.col("subject_id").is_in(cand["subject_id"].unique().implode()) & pl.col("time").is_not_null()
                      & pl.col("numeric_value").is_null())
              .select("subject_id", "time", "code").unique())
    raw = (events.filter(pl.col("subject_id").is_in(cand["orig_subject_id"].unique().implode()))
           .select(pl.col("subject_id").alias("orig_subject_id"), "time", "code").unique().collect())
    score = (cand.join(stored, on="subject_id").join(raw, on=["orig_subject_id", "time", "code"], how="inner")
             .group_by("subject_id", "orig_subject_id").len())
    n = stored.group_by("subject_id").len().rename({"len": "n"})
    score = cand.join(score, on=["subject_id", "orig_subject_id"], how="left").fill_null(0).join(n, on="subject_id", how="left")
    # Fallback for ties (e.g. patients with numeric events only): aggregated numeric events
    # (code_min / code_max at the time truncated to 1d or 1w, as in section 3.1).
    agg = (pl.read_parquet(f"{cohort_dir}/data/**/*.parquet")
           .filter(pl.col("subject_id").is_in(cand["subject_id"].unique().implode()) & pl.col("time").is_not_null()
                   & pl.col("numeric_value").is_not_null() & pl.col("code").str.contains(r"_(min|max)$"))
           .select("subject_id", "time", pl.col("code").str.replace(r"_(min|max)$", "")).unique())
    raw_n = (events.filter(pl.col("subject_id").is_in(cand["orig_subject_id"].unique().implode()))
             .select(pl.col("subject_id").alias("orig_subject_id"), "time", "code").collect())
    raw_n = pl.concat([raw_n.with_columns(pl.col("time").dt.truncate(u)) for u in ("1d", "1w")]).unique()
    score2 = (cand.join(agg, on="subject_id").join(raw_n, on=["orig_subject_id", "time", "code"], how="inner")
              .group_by("subject_id", "orig_subject_id").len().rename({"len": "len2"}))
    score = score.join(score2, on=["subject_id", "orig_subject_id"], how="left").fill_null(0)
    # Second fallback (patients with static events only): static codes (e.g. GENDER//M) and the age
    # at the prediction time (MEDS_BIRTH, utils.preprocessing.birthdate_to_age).
    st_static = (pl.read_parquet(f"{cohort_dir}/data/**/*.parquet")
                 .filter(pl.col("subject_id").is_in(cand["subject_id"].unique().implode()) & pl.col("time").is_null())
                 .select("subject_id", "code", "numeric_value"))
    raw_s = (events.filter(pl.col("subject_id").is_in(cand["orig_subject_id"].unique().implode())
                           & (pl.col("time").is_null() | (pl.col("code") == "MEDS_BIRTH")))
             .select(pl.col("subject_id").alias("orig_subject_id"), "code", pl.col("time").alias("birth")).collect())
    j = (cand.join(st_static, on="subject_id").join(raw_s, on=["orig_subject_id", "code"], how="inner")
         .with_columns(ok=pl.when(pl.col("code") == "MEDS_BIRTH")
                       .then(((pl.col("prediction_time") - pl.col("birth")) / pl.duration(days=365) - pl.col("numeric_value")).abs() < 1e-3)
                       .otherwise(True)))
    score3 = j.filter("ok").group_by("subject_id", "orig_subject_id").len().rename({"len": "len3"})
    score = score.join(score3, on=["subject_id", "orig_subject_id"], how="left").fill_null(0)
    out = {}
    for sid, g in score.group_by("subject_id"):
        g = g.sort(["len", "len2", "len3"], descending=True)
        top = g.row(0, named=True)
        if g.height > 1 and (g["len"][1], g["len2"][1], g["len3"][1]) == (top["len"], top["len2"], top["len3"]):
            raise RuntimeError(f"{task} s{s} id {sid[0]}: tie between candidates {g.rows()}")
        out[sid[0]] = top["orig_subject_id"]
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tasks", nargs="+", default=TASKS)
    a.add_argument("--exp", default="exp-1k")
    a.add_argument("--n", type=int, default=1000)
    a.add_argument("--out", default="cohort_manifest")
    a = a.parse_args()
    enter_data_root()
    Path(a.out).mkdir(exist_ok=True)
    events = pl.scan_parquet("MEDS_cohort/data/**/*.parquet").select("subject_id", "time", "code")
    for task in a.tasks:
        aces = aces_labels(task)
        n = 886 if task.startswith("myocardial") else a.n
        rows = []
        for s in range(5):
            cdir = Path(f"{a.exp}/{task}/meds/{s}/MEDS_cohort")
            st = pl.read_parquet(f"{cdir}/labels/**/*.parquet").with_columns(pl.col("boolean_value").cast(pl.Int8))
            y = np.asarray(joblib.load(f"{a.exp}/{task}/labels/outcomes_meds_TS_{n}_{s}.joblib")).astype(int)
            assert st.height == len(y) and np.array_equal(st.sort("subject_id")["boolean_value"].to_numpy(), y), (task, s)
            assert st["subject_id"].sort().to_list() == list(range(len(y))), (task, s, "ids are not 0..n-1")
            m = st.join(aces, on=["prediction_time", "boolean_value"], how="left")
            assert m["orig_subject_id"].null_count() == 0, (task, s, "unmatched patient")
            k = m.group_by("subject_id").agg(pl.col("orig_subject_id").n_unique().alias("k"))
            amb = k.filter(pl.col("k") > 1)["subject_id"]
            fixed = dict(m.filter(~pl.col("subject_id").is_in(amb.implode())).select("subject_id", "orig_subject_id").unique().iter_rows())
            if len(amb):
                fixed.update(resolve(task, s, m.filter(pl.col("subject_id").is_in(amb.implode())).select("subject_id", "orig_subject_id", "prediction_time").unique(), cdir, events))
            assert len(fixed) == len(y) and len(set(fixed.values())) == len(y), (task, s, "not one-to-one")
            df = st.with_columns(pl.col("subject_id").replace_strict(fixed).alias("orig_subject_id"), pl.lit(s).alias("subsample"))
            rows.append(df.select("subsample", "subject_id", "orig_subject_id", "prediction_time", "boolean_value").sort("subject_id"))
            print(f"{task} s{s}: {len(y)} patients, {len(amb)} resolved by events", flush=True)
        pl.concat(rows).write_csv(f"{a.out}/{task}.csv")


if __name__ == "__main__":
    main()
