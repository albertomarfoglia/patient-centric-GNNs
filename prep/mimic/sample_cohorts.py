"""Step 3: draw the task cohorts from the MEDS dataset and the ACES labels.

For every task of --config, num_of_samples subsamples of sample_size patients (half positive,
half negative, seed 1234), restricted to the task's input window, with timed numeric values
aggregated to min/max per `agg` period, and codes kept only if they occur in more than
sample_size/5 events. Writes exp-1k/<task>/meds/<s>/MEDS_cohort and the label array
exp-1k/<task>/labels/outcomes_meds_TS_<n>_<s>.joblib (patients are re-indexed 0..n-1).

    python prep/mimic/sample_cohorts.py [--config prep/mimic/cohorts/article.yaml] [--exp exp-1k]

Resumable per task. The draw is deterministic (labels sorted, group_by(maintain_order=True)).
The re-indexing of patient ids (utils.preprocessing.regenerate_ids) is not: it depends on the
order of a streaming join. To rebuild the exact cohorts of the article, use the cohort
manifest (rebuild_from_manifest.py) instead of this script.
"""

import argparse
from pathlib import Path

import joblib
import polars as pl
import yaml

from paths import ARTICLE, enter_data_root
from pipeline_steps import init_dirs, iter_tasks
from utils.preprocessing import (
    PREFIX_MAP,
    birthdate_to_age,
    create_meds_cohort,
    filter_by_treshold,
    meds_core_columns,
    parse_blood_pressure_values,
    process_codes,
    regenerate_ids,
    remove_long_text,
    window_dict,
)


def generate_samples(n_folds, labels, size, seed, low_true_values=False):
    labels = labels.sort(["subject_id", "prediction_time"])
    true_values = (
        labels.filter(pl.col("boolean_value"))
        .group_by("subject_id", maintain_order=True)
        .agg(pl.all().sample(n=1, seed=seed))
        .explode(pl.all().exclude("subject_id"))
        .collect()
    )
    false_values = (
        labels.filter(~pl.col("boolean_value"))
        .join(true_values.select("subject_id").lazy(), on="subject_id", how="anti", maintain_order="left")
        .group_by("subject_id", maintain_order=True)
        .agg(pl.all().sample(n=1, seed=seed))
        .explode(pl.all().exclude("subject_id"))
        .collect()
    )
    fold_length = int(size / 2)
    false_values = false_values.sample(n=fold_length * n_folds, shuffle=True, seed=seed)
    false_samples = [false_values.slice(i * fold_length, fold_length) for i in range(n_folds)]
    if low_true_values:
        true_samples = [true_values.sample(n=fold_length, shuffle=True, seed=seed) for _ in range(n_folds)]
    else:
        true_values = true_values.sample(n=fold_length * n_folds, shuffle=True, seed=seed)
        true_samples = [true_values.slice(i * fold_length, fold_length) for i in range(n_folds)]
    return [pl.concat([false_samples[i], true_samples[i]]) for i in range(n_folds)]


def build_events_base(events, sample, scfg):
    base = (
        events.join(sample.lazy(), on="subject_id", how="inner")
        .with_columns(remove_long_text)
        .with_columns(birthdate_to_age)
        .filter(window_dict[scfg["window"]])
    )
    base = parse_blood_pressure_values(base).with_columns(regenerate_ids).select(meds_core_columns)
    return base


def split_event_types(events_base, scfg):
    static_codes = (
        events_base.filter(pl.col("time").is_null() & pl.col("numeric_value").is_null())
        .sort(["subject_id", "code"])
        .unique(subset=["subject_id", "code"], keep="last")
    )
    static_numeric = (
        events_base.filter(pl.col("time").is_null() & pl.col("numeric_value").is_not_null())
        .sort(["subject_id", "code"])
        .unique(subset=["subject_id", "code"], keep="last")
    )
    dynamic_numeric = (
        events_base.filter(pl.col("time").is_not_null() & pl.col("numeric_value").is_not_null())
        .with_columns(pl.col("time").dt.truncate(scfg["agg"]).alias("time"))
        .sort(["subject_id", "code", "time"])
        .group_by(["subject_id", "code", "time"])
        .agg(
            [
                pl.col("numeric_value").min().alias("min"),
                pl.col("numeric_value").max().alias("max"),
                pl.col("prediction_time").last(),
                pl.col("boolean_value").last(),
            ]
        )
    )
    dynamic_numeric = (
        dynamic_numeric.unpivot(
            index=["subject_id", "code", "time", "prediction_time", "boolean_value"],
            on=["min", "max"],
            variable_name="stat",
            value_name="numeric_value",
        )
        .with_columns(pl.concat_str([pl.col("code"), pl.lit("_"), pl.col("stat")]).alias("code"))
        .drop("stat")
        .select(meds_core_columns)
    ).filter(pl.col("numeric_value").is_not_null())
    dynamic_codes = events_base.filter(pl.col("time").is_not_null() & pl.col("numeric_value").is_null())
    return static_codes, static_numeric, dynamic_numeric, dynamic_codes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="exp-1k")
    p.add_argument("--config", default=str(ARTICLE))
    a = p.parse_args()
    a.config = str(Path(a.config).resolve())
    enter_data_root()
    with open(a.config) as f:
        config = yaml.safe_load(f)

    events = pl.scan_parquet("MEDS_cohort/data/**/*.parquet", low_memory=True).select(
        "subject_id", "time", "code", "numeric_value", "text_value"
    )
    for group_name, scfg in iter_tasks(config):
        n, k = scfg["sample_size"], scfg["num_of_samples"]
        lab_dir = Path(f"{a.exp}/{scfg['task']}/labels")
        if all((lab_dir / f"outcomes_meds_TS_{n}_{i}.joblib").exists() for i in range(k)):
            print(f"skip {scfg['task']} (done)", flush=True)
            continue
        print(f"\n=== Group: {group_name} ===\nRunning task: {scfg['task']}", flush=True)
        outcomes = pl.scan_parquet(f"MEDS_cohort/labels/{scfg['task']}/**/*.parquet").select(
            "subject_id", "prediction_time", "boolean_value"
        )
        samples = generate_samples(labels=outcomes, n_folds=k, size=n, seed=1234,
                                   low_true_values=scfg["fixed_true"])
        TRESHOLD = n / 5
        print("TRESHOLD: > ", TRESHOLD)
        for index, sample in enumerate(samples):
            export_dir, outcomes_dir, meds_cohort_dir = init_dirs(scfg["task"], index, root=a.exp)
            events_base = build_events_base(events, sample, scfg)
            parts = split_event_types(events_base, scfg)
            final_events = filter_by_treshold(pl.concat(list(parts)), TRESHOLD).collect(engine="streaming")
            print(f"TOTAL EVENTS: {len(final_events)}")
            print(f"TOTAL CODES: {len(final_events.group_by('code').len())}")
            (_, _, split_l) = create_meds_cohort(final_events, orig_dir="MEDS_cohort", output_dir=meds_cohort_dir,
                                                 columns=["subject_id", "code", "time", "numeric_value"])
            process_codes(input_parquet=f"{meds_cohort_dir}/metadata/codes.parquet",
                          output_dir=f"{meds_cohort_dir}/mimic_external_codes", prefix_map=PREFIX_MAP)
            # Written last: marks the subsample as done.
            joblib.dump(value=split_l.sort("subject_id")["boolean_value"].to_numpy(),
                        filename=f"{outcomes_dir}/outcomes_meds_TS_{n}_{index}.joblib")


if __name__ == "__main__":
    main()
