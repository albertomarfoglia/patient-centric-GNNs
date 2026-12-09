"""NEUROVASC: synthetic cohort -> MEDS -> MEDS-RDF (Base, Partial, Full), as used in the article.

Steps (one command each, or `all`):
  source   download the synthetic cohort (10,000 patients) from TeamHeKA/neurovasc at a fixed
           commit, shuffle it (random_state 42), write the outcome labels and the MEDS-extract
           input tables (pre_MEDS/)
  meds     MEDS-extract ETL with MESSY.yaml -> MEDS_cohort/
  convert  meds2rdf (schemas {CODES}) in the three subject-event linking modes
           -> exports/<mode>/meds_10000/*.nt and exports/<mode>/labels/

    python prep/neurovasc/prepare.py all

The data directory is <repo>/data/neurovasc unless NEUROVASC_DATA points elsewhere.
Environments: `source` and `meds` need MEDS-extract (environments/prep.txt), `convert` needs
meds2rdf v2.0.0 (environments/meds2rdf.txt).
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = Path(os.environ.get("NEUROVASC_DATA", REPO / "data" / "neurovasc")).resolve()

# Synthetic NEUROVASC cohort (Jhee et al., 2025), pinned to the commit used for the article.
SOURCE_URL = ("https://raw.githubusercontent.com/TeamHeKA/neurovasc/"
              "21b793e3769f6730501b20cb5594f5b70c4768f6/exp/data/syn_data_10000.csv")
NUM_PATIENTS = 10000
TIME_OPT = "TS"
ETL_INPUT, ETL_INTERMEDIATE, ETL_OUTPUT, EXPORT_DIR = "raw_input", "pre_MEDS", "MEDS_cohort", "exports"
ETL_LABELS = f"{EXPORT_DIR}/labels"
LABELS = f"{ETL_LABELS}/outcomes_meds_{TIME_OPT}_{NUM_PATIENTS}.joblib"


def source():
    import joblib
    import pandas as pd

    from utils.pre_MEDS import generate_meds_preprocessed

    for d in (ETL_INPUT, ETL_INTERMEDIATE, ETL_LABELS):
        os.makedirs(d, exist_ok=True)
    df_input = pd.read_csv(SOURCE_URL, index_col=0)
    df_input.to_csv(f"{ETL_INPUT}/syn_data_{NUM_PATIENTS}.csv")
    df_input = df_input.sample(frac=1, random_state=42).reset_index(drop=True)
    df_input = df_input.rename(columns={"output": "outcome"})
    joblib.dump(df_input["outcome"].astype(int).to_list(), LABELS)
    df_input_no_outcome = df_input.iloc[0:NUM_PATIENTS].drop(columns=["outcome"])
    generate_meds_preprocessed(df_input_no_outcome, output_path=ETL_INTERMEDIATE)
    shutil.copy(HERE / "neurovasc_codes.csv", f"{ETL_INTERMEDIATE}/neurovasc_codes.csv")
    print("NEUROVASC data ready for MEDS-Extract")


def meds():
    from MEDS_transforms.runner import main

    shutil.rmtree(ETL_OUTPUT, ignore_errors=True)
    main([
        "pkg://MEDS_extract.configs._extract.yaml",
        "--overrides",
        f"input_dir={ETL_INTERMEDIATE}",
        f"output_dir={ETL_OUTPUT}",
        f"event_conversion_config_fp={HERE / 'MESSY.yaml'}",
        "dataset.name=Neurovasc",
        "dataset.version=1.0",
    ])


def convert(modes):
    from meds2rdf import MedsRDFConverter
    from meds2rdf.config import Config, MEDSSchema, SemanticMode
    from meds2rdf.sinks import NTriplesSink

    for mode in modes:
        sm = SemanticMode[mode.upper()]
        out = Path(EXPORT_DIR) / sm.name.lower()
        export_dir = out / f"meds_{NUM_PATIENTS}"
        if Path(f"{export_dir}.done").exists():
            print(f"skip {export_dir} (done)")
            continue
        shutil.rmtree(export_dir, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        MedsRDFConverter(ETL_OUTPUT).convert(sink=NTriplesSink(export_dir, gzip_mode=False),
                                             cfg=Config(schemas={MEDSSchema.CODES}, mode=sm))
        shutil.rmtree(out / "labels", ignore_errors=True)
        shutil.copytree(ETL_LABELS, out / "labels")
        Path(f"{export_dir}.done").write_text("")
        print(f"converted {mode} -> {export_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["source", "meds", "convert", "all"])
    p.add_argument("--modes", nargs="+", default=["base", "partial", "full"])
    a = p.parse_args()
    sys.path.insert(0, str(HERE))
    DATA.mkdir(parents=True, exist_ok=True)
    os.chdir(DATA)
    if a.step in ("source", "all"):
        source()
    if a.step in ("meds", "all"):
        meds()
    if a.step in ("convert", "all"):
        convert(a.modes)


if __name__ == "__main__":
    main()
