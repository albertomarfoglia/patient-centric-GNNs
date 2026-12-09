"""Round-trip fidelity and scalability of the MEDS -> MEDS-RDF conversion (Table 2).

    python prep/round_trip/round_trip.py sample      [--datasets ...]   # 5 x 100-patient MEDS samples
    python prep/round_trip/round_trip.py evaluate    [--datasets ...] [--tag TAG]
    python prep/round_trip/round_trip.py table       [--tag TAG]        # Table 2 rows (csv)
    python prep/round_trip/round_trip.py scalability [--datasets ...]   # complete datasets, plain / gzip

Datasets: NEUROVASC, MIMIC, eICU, NWICU, read from <repo>/data/<name in lower case>/MEDS_cohort
(prep/neurovasc/prepare.py, prep/mimic/meds_etl.sh, prep/eicu/meds_etl.sh, prep/nwicu/meds_etl.sh).
Samples, graphs and results are written to <repo>/data/round_trip (ROUND_TRIP_DATA overrides it):
    <DATASET>/meds/<k>/MEDS_cohort          sample k (subject splits 80/10/10)
    <DATASET>/rdf_<tag>/meds_100_<k>/*.nt   its MEDS-RDF export (dataset metadata, codes, splits)
    results_<tag>/<DATASET>__<k>.json       fidelity report of sample k
    scalability.csv                         conversion time and size of the complete datasets
`evaluate` converts with the meds2rdf installed in the environment; --tag names the conversion
(default: the meds2rdf version). The values of the article were obtained with meds2rdf at commit
86e39ff (branch feature/performance-scalability, environments/meds2rdf-table2.txt) on the samples
drawn for the first submission; those samples were drawn without a seed, and three of the four
datasets require credentialed access, so they are not distributed. `sample` now draws with fixed
seeds.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"
OUT = Path(os.environ.get("ROUND_TRIP_DATA", DATA / "round_trip")).resolve()
DATASETS = ["NEUROVASC", "MIMIC", "eICU", "NWICU"]
SAMPLES, SIZE, SEED = 5, 100, 1234
MEDS_BASE_IRI = "https://teamheka.github.io/meds-ontology#"


def meds_root(dataset: str) -> Path:
    return DATA / dataset.lower() / "MEDS_cohort"


# ---------------------------------------------------------------- sampling (analysis notebook, cell 1)
def split_events(dt: pl.DataFrame):
    subjects = dt.select("subject_id").unique().sample(fraction=1.0, shuffle=True, seed=SEED)
    n = subjects.height
    train_end, held_out_end = int(0.8 * n), int(0.9 * n)
    subjects = subjects.with_columns(
        pl.when(pl.arange(0, n) < train_end).then(pl.lit("train"))
        .when(pl.arange(0, n) < held_out_end).then(pl.lit("held_out"))
        .otherwise(pl.lit("tuning")).alias("split"))
    return subjects, dt.join(subjects, on="subject_id", how="left")


def create_meds_cohort(events: pl.DataFrame, orig_dir: Path, output_dir: Path,
                       columns=("subject_id", "code", "time", "numeric_value", "text_value")):
    (output_dir / "metadata").mkdir(parents=True, exist_ok=True)
    split_s, split_e = split_events(events)
    split_s.write_parquet(output_dir / "metadata/subject_splits.parquet")
    codes = events.select("code").unique()
    pl.read_parquet(orig_dir / "metadata/codes.parquet").join(codes, on="code", how="inner").write_parquet(
        output_dir / "metadata/codes.parquet")
    shutil.copy(orig_dir / "metadata/dataset.json", output_dir / "metadata/dataset.json")
    for split in ["train", "held_out", "tuning"]:
        (output_dir / f"data/{split}").mkdir(parents=True, exist_ok=True)
        (output_dir / f"labels/{split}").mkdir(parents=True, exist_ok=True)
        split_e.filter(pl.col("split") == split).select(list(columns)).write_parquet(output_dir / f"data/{split}/0.parquet")


def sample(dataset: str):
    """SAMPLES samples of SIZE patients. As in the notebook, except that each sample is drawn with a
    fixed seed (SEED + k; the notebook drew them without a seed)."""
    lf = pl.scan_parquet(f"{meds_root(dataset)}/data/**/*.parquet", low_memory=True)
    if "text_value" not in lf.collect_schema():
        lf = lf.with_columns(pl.lit(None, dtype=pl.Utf8).alias("text_value"))
    events = lf.select("subject_id", "time", "code", "numeric_value", "text_value")
    patients = (events.unique("subject_id").select("subject_id").collect(engine="streaming")
                .sort("subject_id").sample(n=SIZE * SAMPLES, shuffle=True, seed=SEED))
    for k in range(SAMPLES):
        out = OUT / dataset / "meds" / str(k) / "MEDS_cohort"
        if (out / "metadata/subject_splits.parquet").exists():
            print(f"skip {dataset} sample {k} (exists)")
            continue
        chosen = patients.sample(n=SIZE, shuffle=True, seed=SEED + k)
        sub = events.join(chosen.lazy(), on="subject_id", how="inner").collect(engine="streaming")
        print(f"{dataset} sample {k}: {len(sub)} events, {sub['code'].n_unique()} codes", flush=True)
        create_meds_cohort(sub, meds_root(dataset), out)


# ---------------------------------------------------------------- fidelity
def default_tag() -> str:
    from importlib.metadata import version
    return version("meds2rdf")


def evaluate(dataset: str, tag: str):
    import fidelity as F
    from meds2rdf import Config, MEDSSchema, MedsRDFConverter, NTriplesSink

    res_dir = OUT / f"results_{tag}"
    res_dir.mkdir(parents=True, exist_ok=True)
    for k in range(SAMPLES):
        res = res_dir / f"{dataset}__{k}.json"
        if res.exists():
            continue
        meds = OUT / dataset / "meds" / str(k) / "MEDS_cohort"
        rdf = OUT / dataset / f"rdf_{tag}" / f"meds_{SIZE}_{k}"
        if not (rdf / ".done").exists():
            shutil.rmtree(rdf, ignore_errors=True)
            schemas = {MEDSSchema.DATASET_METADATA, MEDSSchema.CODES, MEDSSchema.SPLITS}  # labels are not part of the round trip
            MedsRDFConverter(str(meds)).convert(sink=NTriplesSink(rdf, gzip_mode=False), cfg=Config(schemas=schemas))
            (rdf / ".done").write_text("")
        idx = F._build_rdf_index(str(rdf), MEDS_BASE_IRI)
        rep = F.compute_fidelity_with_join(
            F.load_meds_events(str(meds)), F.reconstruct_events(idx, MEDS_BASE_IRI), dataset,
            orig_codes=F.load_meds_codes(str(meds)), recon_codes=F.reconstruct_codes(idx, MEDS_BASE_IRI),
            orig_splits=F.load_meds_splits(str(meds)), recon_splits=F.reconstruct_splits(idx, MEDS_BASE_IRI))
        d = rep.to_dict()
        dup = re.search(r"([\d.]+)% of events", d["notes"])
        d.update(dataset=dataset, tag=tag, sample=k, duplicate_pct=float(dup.group(1)) if dup else 0.0)
        res.write_text(json.dumps(d))
        print(f"{dataset} sample {k}: done", flush=True)


def table(tag: str):
    """Table 2 rows: means over the samples, SD for the null rates, min-max for duplicate-key rows."""
    import pandas as pd

    rows = [json.loads(p.read_text()) for p in sorted((OUT / f"results_{tag}").glob("*.json"))]
    d = pd.DataFrame(rows)
    out = {}
    for ds in DATASETS:
        g = d[d.dataset == ds]
        if g.empty:
            continue
        m, sd = g.mean(numeric_only=True), g.std(numeric_only=True)
        out[ds] = {
            "Events (original / reconstructed)": f"{m.n_events_original:,.0f} / {m.n_events_reconstructed:,.0f}",
            "Structural completeness": round(m.structural_completeness, 4),
            "Subjects (original / reconstructed)": f"{m.n_subjects_original:,.0f} / {m.n_subjects_reconstructed:,.0f}",
            "Subject completeness": round(m.subject_completeness, 4),
            **{f"Fidelity {c}": round(m[f"fidelity_{c}"], 4) for c in ("subject_id", "code", "time", "numeric_value", "text_value")},
            "Numeric max abs. error": m.numeric_max_abs_error, "Numeric mean abs. error": m.numeric_mean_abs_error,
            "Temporal max delta (s)": m.time_max_delta_seconds, "Temporal mean delta (s)": m.time_mean_delta_seconds,
            "Codes (original / reconstructed)": f"{m.n_codes_original:,.0f} / {m.n_codes_reconstructed:,.0f}",
            "Code completeness": round(m.code_completeness, 4),
            "Null rate numeric_value (orig.)": f"{m.null_rate_orig_numeric_value:.3f} ± {sd.null_rate_orig_numeric_value:.3f}",
            "Null rate text_value (orig.)": f"{m.null_rate_orig_text_value:.3f} ± {sd.null_rate_orig_text_value:.4f}",
            "Duplicate-key rows (% of events)": f"{g.duplicate_pct.min():.1f}-{g.duplicate_pct.max():.1f}%",
            "Samples": len(g),
        }
    t = pd.DataFrame(out)
    t.to_csv(OUT / f"table2_{tag}.csv")
    print(t.to_string())


# ---------------------------------------------------------------- scalability
def scalability(dataset: str):
    """Convert the complete dataset (schemas {CODES}) as plain and as gzip N-Triples; record time and size."""
    from importlib.metadata import version

    from meds2rdf import Config, MEDSSchema, MedsRDFConverter, NTriplesSink

    rows = []
    for gz in (False, True):
        out = OUT / "scalability" / dataset / ("gzip" if gz else "plain")
        shutil.rmtree(out, ignore_errors=True)
        t0 = time.perf_counter()
        MedsRDFConverter(str(meds_root(dataset))).convert(sink=NTriplesSink(out, gzip_mode=gz),
                                                          cfg=Config(schemas={MEDSSchema.CODES}))
        secs = time.perf_counter() - t0
        size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
        rows.append({"dataset": dataset, "gzip": gz, "seconds": round(secs, 1), "bytes": size,
                     "meds2rdf": version("meds2rdf")})
        print(rows[-1], flush=True)
    f = OUT / "scalability.csv"
    old = pl.read_csv(f).filter(pl.col("dataset") != dataset) if f.exists() else None
    new = pl.DataFrame(rows)
    (pl.concat([old, new]) if old is not None else new).write_csv(f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["sample", "evaluate", "table", "scalability"])
    p.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    p.add_argument("--tag", help="name of the conversion (default: installed meds2rdf version)")
    a = p.parse_args()
    sys.path.insert(0, str(HERE))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = a.tag or (default_tag() if a.step in ("evaluate", "table") else None)
    for ds in a.datasets:
        if a.step == "sample":
            sample(ds)
        elif a.step == "evaluate":
            evaluate(ds, tag)
        elif a.step == "scalability":
            scalability(ds)
    if a.step == "table":
        table(tag)


if __name__ == "__main__":
    main()
