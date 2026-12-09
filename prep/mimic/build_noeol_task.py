"""Label-proximity sensitivity check: 30-day post-discharge mortality without end-of-life codes.

Builds post_hospital_discharge_mortality_30d_noeol from post_hospital_discharge_mortality_30d:
same subsamples, patients and labels (hence the same folds), without the codes ICD-10 Z66
("Do not resuscitate") and chart item 223758 ("Code Status") in the events and in the
label-free feature matrix (metrics_1000/X.joblib). Then run nested_selection.py,
nested_baselines.py, convert_nested.py --mode full and the RGCN on this task.

    python prep/mimic/build_noeol_task.py
"""
import shutil
from pathlib import Path

import joblib
import polars as pl

from paths import enter_data_root

enter_data_root()

SRC, DST = "post_hospital_discharge_mortality_30d", "post_hospital_discharge_mortality_30d_noeol"
DROP = ["DIAGNOSIS//ICD//10//Z66", "LAB//223758//UNK"]
N = 1000

for exp in ("exp-1k", "exp-1k-0.9"):
    d = Path(exp) / DST / "labels"
    d.mkdir(parents=True, exist_ok=True)
    for f in (Path(exp) / SRC / "labels").glob("*.joblib"):
        shutil.copy2(f, d / f.name)
for s in range(5):
    src, dst = Path("exp-1k") / SRC / "meds" / str(s), Path("exp-1k") / DST / "meds" / str(s)
    if (dst / "done").exists():
        continue
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src / "MEDS_cohort", dst / "MEDS_cohort", ignore=shutil.ignore_patterns("data"))
    nd = 0
    for f in sorted((src / "MEDS_cohort" / "data").rglob("*.parquet")):
        df = pl.read_parquet(f)
        out = df.filter(~pl.col("code").is_in(DROP))
        nd += df.height - out.height
        o = dst / "MEDS_cohort" / "data" / f.relative_to(src / "MEDS_cohort" / "data")
        o.parent.mkdir(parents=True, exist_ok=True)
        out.write_parquet(o)
    X = joblib.load(src / f"metrics_{N}" / "X.joblib")
    names = joblib.load(src / f"metrics_{N}" / "feature_names.joblib")
    keep = [i for i, n in enumerate(names) if not any(n.startswith(c) for c in DROP)]
    assert len(names) - len(keep) >= 1 and list(X.columns) == list(names)
    (dst / f"metrics_{N}").mkdir(parents=True)
    joblib.dump(X.iloc[:, keep], dst / f"metrics_{N}" / "X.joblib")
    joblib.dump([names[i] for i in keep], dst / f"metrics_{N}" / "feature_names.joblib")
    (dst / "done").touch()
    print(f"s{s}: removed {nd} events, {len(names) - len(keep)} feature columns "
          f"({[n for n in names if any(n.startswith(c) for c in DROP)]})", flush=True)
