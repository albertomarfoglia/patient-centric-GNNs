"""Replace the patients of one subsample who have no event left after the top-10% filter.

Finds the members of the subsample without any event whose code is in the subsample's top-10%
list, replaces each with an unused patient of the same label (fixed order: patients unused by
the five subsamples, shuffled with the sampling seed) who has at least one such event, and
rebuilds the subsample as sample_cohorts.py does. Afterwards rerun tabular_models.py and the
shap/filter steps for that subsample; repeat if patients are lost again. Members and changes are
kept in <exp>/<task>/meds/<s>/{sample_subjects.parquet,topup_log.json} (original ids, private).

    python prep/mimic/topup_cohort.py --task first_48_in_hospital_los_v2 --subsample 2 [--check-only]

Exit code: 0 = nothing to do, 3 = subsample rebuilt.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import polars as pl
import yaml

from paths import ARTICLE, enter_data_root
from pipeline_steps import init_dirs, iter_tasks
from sample_cohorts import build_events_base, generate_samples, split_event_types
from utils.preprocessing import (PREFIX_MAP, birthdate_to_age, create_meds_cohort, filter_by_treshold,
                                 meds_core_columns, parse_blood_pressure_values, process_codes,
                                 remove_long_text, window_dict)
from utils.shap_explainer import clean_xgb_feature_name

QUANTILE = 0.9
BATCH = 200


def events_original_ids(events, sample, scfg, threshold):
    """Section 3.1 events of `sample` with the original subject ids (build_events_base
    without regenerate_ids), after split_event_types and the code threshold."""
    base = (events.join(sample.lazy(), on="subject_id", how="inner")
            .with_columns(remove_long_text).with_columns(birthdate_to_age)
            .filter(window_dict[scfg["window"]]))
    base = parse_blood_pressure_values(base).select(meds_core_columns)
    parts = split_event_types(base, scfg)
    df = pl.concat(list(parts))
    if threshold is not None:
        df = filter_by_treshold(df, threshold)
    return df.collect(engine="streaming")


def has_top(df: pl.DataFrame, feats: list) -> pl.DataFrame:
    """subject_id -> True if the patient has at least one event with a top-10% code."""
    return (df.select("subject_id", "code").unique()
            .with_columns(pl.col("code").map_elements(clean_xgb_feature_name, return_dtype=pl.Utf8)
                          .is_in(feats).alias("top"))
            .group_by("subject_id").agg(pl.col("top").any()))


def pool(outcomes, seed):
    """One label row per patient, as generate_samples draws them (positives first;
    negatives exclude every patient with a positive row)."""
    o = outcomes.sort(["subject_id", "prediction_time"])
    t = (o.filter(pl.col("boolean_value")).group_by("subject_id", maintain_order=True)
         .agg(pl.all().sample(n=1, seed=seed)).explode(pl.all().exclude("subject_id")).collect())
    f = (o.filter(~pl.col("boolean_value"))
         .join(t.select("subject_id").lazy(), on="subject_id", how="anti", maintain_order="left")
         .group_by("subject_id", maintain_order=True)
         .agg(pl.all().sample(n=1, seed=seed)).explode(pl.all().exclude("subject_id")).collect())
    return t, f


def write_sample(sample, scfg, exp, index):
    """Section 3.1 for one sample (same calls as run_section_3_1.main)."""
    events = pl.scan_parquet("MEDS_cohort/data/**/*.parquet", low_memory=True).select(
        "subject_id", "time", "code", "numeric_value", "text_value")
    export_dir, outcomes_dir, meds_cohort_dir = init_dirs(scfg["task"], index, root=exp)
    parts = split_event_types(build_events_base(events, sample, scfg), scfg)
    final = filter_by_treshold(pl.concat(list(parts)), scfg["sample_size"] / 5).collect(engine="streaming")
    print(f"TOTAL EVENTS: {len(final)}\nTOTAL CODES: {len(final.group_by('code').len())}", flush=True)
    (_, _, split_l) = create_meds_cohort(final, orig_dir="MEDS_cohort", output_dir=meds_cohort_dir,
                                         columns=["subject_id", "code", "time", "numeric_value"])
    process_codes(input_parquet=f"{meds_cohort_dir}/metadata/codes.parquet",
                  output_dir=f"{meds_cohort_dir}/mimic_external_codes", prefix_map=PREFIX_MAP)
    joblib.dump(value=split_l.sort("subject_id")["boolean_value"].to_numpy(),
                filename=f"{outcomes_dir}/outcomes_meds_TS_{scfg['sample_size']}_{index}.joblib")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ARTICLE))
    p.add_argument("--exp", default="exp-1k")
    p.add_argument("--task", required=True)
    p.add_argument("--subsample", type=int, required=True)
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    a.config = str(Path(a.config).resolve())
    enter_data_root()
    scfg = next(c for _, c in iter_tasks(yaml.safe_load(open(a.config))) if c["task"] == a.task)
    n, k, s, seed = scfg["sample_size"], scfg["num_of_samples"], a.subsample, 1234
    sdir = Path(f"{a.exp}/{a.task}/meds/{s}")
    feats = list(np.load(sdir / f"metrics_{n}/xgboost/features_{QUANTILE}.npy", allow_pickle=True).tolist())

    events = pl.scan_parquet("MEDS_cohort/data/**/*.parquet", low_memory=True).select(
        "subject_id", "time", "code", "numeric_value", "text_value")
    outcomes = pl.scan_parquet(f"MEDS_cohort/labels/{a.task}/**/*.parquet").select(
        "subject_id", "prediction_time", "boolean_value")
    samples = generate_samples(labels=outcomes, n_folds=k, size=n, seed=seed, low_true_values=scfg["fixed_true"])
    members_fp, log_fp = sdir / "sample_subjects.parquet", sdir / "topup_log.json"
    sample = pl.read_parquet(members_fp) if members_fp.exists() else samples[s]
    log = json.loads(log_fp.read_text()) if log_fp.exists() else []

    ev = events_original_ids(events, sample, scfg, threshold=n / 5)
    top = sample.select("subject_id", "boolean_value").join(has_top(ev, feats), on="subject_id", how="left")
    lost = top.filter(~pl.col("top").fill_null(False))
    print(f"{a.task} s{s}: {len(sample)} members, {len(lost)} without a top-10% event "
          f"({int(lost['boolean_value'].sum())} positive)", flush=True)
    if len(lost) == 0 or a.check_only:
        sys.exit(0)

    # Unused patients, in a fixed seeded order; never reuse removed or used patients.
    used = set().union(*[set(x["subject_id"].to_list()) for x in samples])
    used |= set(sample["subject_id"].to_list())
    for entry in log:
        used |= set(entry["removed"]) | set(entry["added"])
    t, f = pool(outcomes, seed)
    reserve = {True: t.filter(~pl.col("subject_id").is_in(list(used))).sample(fraction=1.0, shuffle=True, seed=seed),
               False: f.filter(~pl.col("subject_id").is_in(list(used))).sample(fraction=1.0, shuffle=True, seed=seed)}
    need = {True: int(lost["boolean_value"].sum()), False: int((~lost["boolean_value"]).sum())}
    added = []
    for label, m in need.items():
        cand, got, pos = reserve[label], [], 0
        while len(got) < m:
            chunk = cand.slice(pos, BATCH)
            if len(chunk) == 0:
                raise SystemExit(f"not enough eligible patients with label {label}")
            ok = has_top(events_original_ids(events, chunk, scfg, threshold=None), feats).filter("top")
            okset = set(ok["subject_id"].to_list())
            got += [r for r in chunk.iter_rows(named=True) if r["subject_id"] in okset][: m - len(got)]
            pos += BATCH
        added += got
    keep = sample.filter(~pl.col("subject_id").is_in(lost["subject_id"].to_list()))
    new = pl.concat([keep, pl.DataFrame(added, schema=sample.schema)])
    assert len(new) == n and int(new["boolean_value"].sum()) == int(sample["boolean_value"].sum())

    write_sample(new, scfg, a.exp, s)
    new.write_parquet(members_fp)
    log.append({"time": datetime.now().isoformat(timespec="seconds"), "features": str(feats.__len__()) + " codes",
                "removed": lost["subject_id"].to_list(), "added": [r["subject_id"] for r in added]})
    log_fp.write_text(json.dumps(log, indent=1))
    print(f"replaced {len(added)} patients; sample rebuilt", flush=True)
    sys.exit(3)


if __name__ == "__main__":
    main()
