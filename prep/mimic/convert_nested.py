"""Step 8: MEDS-RDF graphs of the nested-selection cohorts (meds2rdf v2.0.0, schemas {CODES}).

Input:  exp-1k-nested[-<q>]/<task>/meds/<s>/fold<k>/MEDS_cohort (nested_selection.py)
Output: exp-1k-nested[-<q>]-<mode>/<task>/meds_<n>_<s>_fold<k>/*.nt (+ .done)

    python prep/mimic/convert_nested.py --task readmission_30d --mode full [--quantile 0.9] [--workers 4]
"""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from paths import enter_data_root, sample_size

SRC, OUT = Path("exp-1k-nested"), Path("exp-1k-nested-full")


def dirs(q, mode="full"):
    """Selections exp-1k-nested[-q]; graphs exp-1k-nested[-q]-<mode> (mode: full / base / partial)."""
    src = SRC if q == 0.9 else Path(f"{SRC}-{q}")
    return src, Path(f"{src}-{mode}")


def convert(args):
    task, n, s, k, q, mode = args
    src, out_root = dirs(q, mode)
    from meds2rdf import Config, MEDSSchema, MedsRDFConverter, NTriplesSink, SemanticMode
    cohort = src / task / "meds" / str(s) / f"fold{k}" / "MEDS_cohort"
    out = out_root / task / f"meds_{n}_{s}_fold{k}"
    if Path(f"{out}.done").exists():
        return f"skip {out}"
    shutil.rmtree(out, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    MedsRDFConverter(str(cohort)).convert(sink=NTriplesSink(out, gzip_mode=False),
                                          cfg=Config(schemas={MEDSSchema.CODES}, mode=SemanticMode[mode.upper()]))
    Path(f"{out}.done").write_text("")
    return f"done {out}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--task", required=True)
    a.add_argument("--n", type=int, help="patients per subsample (default: from prep/mimic/cohorts)")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--quantile", type=float, default=0.9)
    a.add_argument("--mode", default="full", choices=["full", "partial", "base"])
    a = a.parse_args()
    a.n = a.n or sample_size(a.task)
    enter_data_root()
    src, _ = dirs(a.quantile, a.mode)
    jobs = [(a.task, a.n, s, k, a.quantile, a.mode) for s in range(5) for k in range(10)
            if (src / a.task / "meds" / str(s) / f"fold{k}" / "done").exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        for msg in ex.map(convert, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
