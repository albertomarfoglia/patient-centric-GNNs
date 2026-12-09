"""Rebuild the task cohorts of the article exactly from a cohort manifest.

The code of sample_cohorts.py, with the patients and their ids read from the manifest
(build_cohort_manifest.py) instead of being drawn and re-indexed.

    python prep/mimic/rebuild_from_manifest.py --check                 # compare with exp-1k, write nothing
    python prep/mimic/rebuild_from_manifest.py --out exp-1k [--tasks ...]

--check compares the events and the label array of every subsample with the stored cohort;
--out writes MEDS cohorts and label arrays in the exp-1k layout (relative to the data directory).
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import polars as pl
import yaml

from paths import ARTICLE, SENSITIVITY, enter_data_root
from pipeline_steps import init_dirs, iter_tasks
from sample_cohorts import split_event_types
from utils.preprocessing import (PREFIX_MAP, birthdate_to_age, create_meds_cohort, filter_by_treshold,
                                 meds_core_columns, parse_blood_pressure_values, process_codes, remove_long_text,
                                 window_dict)

CONFIGS = [ARTICLE, SENSITIVITY]


def task_settings():
    out = {}
    for c in CONFIGS:
        for _, scfg in iter_tasks(yaml.safe_load(open(c))):
            out[scfg["task"]] = scfg
    return out


def build(events, man: pl.DataFrame, scfg):
    """Section 3.1 cohort of one subsample; ids from the manifest."""
    sample = man.select(pl.col("orig_subject_id").alias("subject_id"), "prediction_time",
                        pl.col("boolean_value").cast(pl.Boolean))
    ids = man.select(pl.col("orig_subject_id").alias("subject_id"), pl.col("subject_id").cast(pl.UInt32).alias("new_id"))
    base = (events.join(sample.lazy(), on="subject_id", how="inner")
            .with_columns(remove_long_text).with_columns(birthdate_to_age).filter(window_dict[scfg["window"]]))
    base = (parse_blood_pressure_values(base).join(ids.lazy(), on="subject_id", how="left")
            .with_columns(pl.col("new_id").alias("subject_id")).drop("new_id").select(meds_core_columns))
    parts = split_event_types(base, scfg)
    return filter_by_treshold(pl.concat(list(parts)), len(man) / 5).collect(engine="streaming")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--manifest", default="cohort_manifest")
    a.add_argument("--tasks", nargs="+")
    a.add_argument("--exp", default="exp-1k", help="stored cohorts (for --check)")
    a.add_argument("--check", action="store_true")
    a.add_argument("--out")
    a = a.parse_args()
    enter_data_root()
    settings = task_settings()
    tasks = a.tasks or sorted(p.stem for p in Path(a.manifest).glob("*.csv"))
    events = pl.scan_parquet("MEDS_cohort/data/**/*.parquet", low_memory=True).select(
        "subject_id", "time", "code", "numeric_value", "text_value")
    cols = ["subject_id", "code", "time", "numeric_value"]
    for task in tasks:
        if task not in settings:
            print(f"{task}: derived task (no section 3.1 settings), skipped", flush=True)
            continue
        scfg = settings[task]
        man_all = pl.read_csv(f"{a.manifest}/{task}.csv", try_parse_dates=True)
        for s in sorted(man_all["subsample"].unique()):
            man = man_all.filter(pl.col("subsample") == s).sort("subject_id")
            n = len(man)
            final = build(events, man, scfg)
            y = man["boolean_value"].to_numpy().astype(int)
            if a.check:
                st = pl.read_parquet(f"{a.exp}/{task}/meds/{s}/MEDS_cohort/data/**/*.parquet").select(cols)
                new = final.select(cols).with_columns(pl.col("subject_id").cast(st.schema["subject_id"]),
                                                      pl.col("numeric_value").cast(st.schema["numeric_value"]))
                same = st.sort(cols, nulls_last=True).equals(new.sort(cols, nulls_last=True))
                ys = np.asarray(joblib.load(f"{a.exp}/{task}/labels/outcomes_meds_TS_{n}_{s}.joblib")).astype(int)
                print(f"{task} s{s}: events {st.height} stored / {new.height} rebuilt, identical={same}; "
                      f"labels identical={np.array_equal(ys, y)}", flush=True)
            if a.out:
                export_dir, outcomes_dir, meds_cohort_dir = init_dirs(task, int(s), root=a.out)
                create_meds_cohort(final, orig_dir="MEDS_cohort", output_dir=meds_cohort_dir,
                                   columns=["subject_id", "code", "time", "numeric_value"])
                process_codes(input_parquet=f"{meds_cohort_dir}/metadata/codes.parquet",
                              output_dir=f"{meds_cohort_dir}/mimic_external_codes", prefix_map=PREFIX_MAP)
                joblib.dump(value=y, filename=f"{outcomes_dir}/outcomes_meds_TS_{n}_{s}.joblib")


if __name__ == "__main__":
    main()
