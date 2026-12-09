"""Steps 5-6: non-nested SHAP selection, filtering and RDF conversion.

    python prep/mimic/pipeline_steps.py shap     --exp exp-1k        # top 10% codes by SHAP (XGBoost)
    python prep/mimic/pipeline_steps.py filter   --exp exp-1k        # -> exp-1k-0.9 (filtered cohorts)
    python prep/mimic/pipeline_steps.py convert  --src exp-1k-0.9 --modes base partial full
    python prep/mimic/pipeline_steps.py convert  --src exp-1k     --modes base partial
    python prep/mimic/pipeline_steps.py averages --exp exp-1k-0.9   # tabular summary

`convert` runs meds2rdf (v2.0.0, schemas {CODES}) once per subject-event linking mode and writes
<src>-<mode>/<task>/meds_<n>_<s>/*.nt. These graphs are used by the final grid of the article
(rows without selection and computational cost); the predictive results with selection use the
nested selection (nested_selection.py). --quantile changes the retention threshold
(0.9 = top 10%). Each finished unit writes a .done marker; reruns skip finished units.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import joblib
import numpy as np
import polars as pl
import yaml

from paths import ARTICLE, enter_data_root

QUANTILE = 0.9


def iter_tasks(config):
    for group_name, experiments in config["experiments"].items():
        for scfg in experiments:
            yield group_name, scfg


def init_dirs(task_name: str, index: int, root="exports"):
    """As in the notebook (cell 'Preprocessing pipeline')."""
    export_dir = f"{root}/{task_name}"
    outcomes_dir = f"{export_dir}/labels"
    meds_cohort_dir = f"{export_dir}/meds/{index}/MEDS_cohort"
    os.makedirs(export_dir, exist_ok=True)
    os.makedirs(outcomes_dir, exist_ok=True)
    os.makedirs(meds_cohort_dir, exist_ok=True)
    os.makedirs(f"{export_dir}/meds/{index}/MEDS_cohort/metadata", exist_ok=True)
    return export_dir, outcomes_dir, meds_cohort_dir


def _done(path):
    return Path(f"{path}.done").exists()


def _mark(path):
    Path(f"{path}.done").write_text("")


def shap_step(config, exp):
    """3.3) Explain results through SHAP."""
    import shap
    from rdflib import Namespace

    from utils.shap_explainer import sanitize_for_uri, save_best_features, save_top_shap_features_per_class

    NS_DATA = Namespace("https://teamheka.github.io/meds-data/")
    NS_ONTO = Namespace("https://teamheka.github.io/meds-ontology#")
    NS_CODE = Namespace(f"{NS_DATA}code/")
    MODEL = "xgboost"
    CLASSES = ["TRUE", "FALSE"]

    for group_name, scfg in iter_tasks(config):
        for i in range(scfg["num_of_samples"]):
            EXPORT_DIR = f"{exp}/{scfg['task']}/meds/{i}/metrics_{scfg['sample_size']}"
            marker = f"{EXPORT_DIR}/{MODEL}/shap_{QUANTILE}"
            if _done(marker):
                continue
            print(f"[shap] {scfg['task']} {i}", flush=True)
            feature_names = joblib.load(f"{EXPORT_DIR}/feature_names.joblib")
            X = joblib.load(f"{EXPORT_DIR}/X.joblib")
            model_dir = Path(f"{EXPORT_DIR}/{MODEL}/models")
            best_model_path = str(max(model_dir.glob(f"{MODEL}_best_fold*_auc_*.joblib"),
                                      key=lambda p: float(p.stem.split("_auc_")[-1])))
            explainer = shap.TreeExplainer(model=joblib.load(best_model_path))
            save_best_features(output_dir=f"{EXPORT_DIR}/{MODEL}", explainer=explainer,
                               feature_names=feature_names, X=X, classes=CLASSES)
            top = save_top_shap_features_per_class(explainer=explainer, X=X, feature_names=feature_names,
                                                   classes=CLASSES, output_dir=f"{EXPORT_DIR}/{MODEL}",
                                                   quantile=QUANTILE)
            all_features = [f for content in top.values() for f in content["features"]]
            mimic_dict = {NS_CODE[sanitize_for_uri(f)]: NS_ONTO[f"has{sanitize_for_uri(f)}"]
                          for f in set(all_features)}
            with open(f"{EXPORT_DIR}/{MODEL}/onto_features_dict_{QUANTILE}.json", "w") as f:
                json.dump(mimic_dict, f, indent=2)
            _mark(marker)


def filter_step(config, exp):
    """3.4) Filter by best features -> <exp>-<QUANTILE>."""
    from utils.preprocessing import PREFIX_MAP, create_meds_cohort, process_codes
    from utils.shap_explainer import clean_xgb_feature_name

    OUTPUT = f"{exp}-{QUANTILE}"
    for group_name, scfg in iter_tasks(config):
        for index in range(scfg["num_of_samples"]):
            EXPORT = f"{exp}/{scfg['task']}/meds/{index}"
            marker = f"{OUTPUT}/{scfg['task']}/meds/{index}/filter"
            if _done(marker):
                continue
            print(f"[filter] {scfg['task']} {index}", flush=True)
            shutil.rmtree(f"{OUTPUT}/{scfg['task']}/meds/{index}", ignore_errors=True)
            outcomes = pl.read_parquet(f"{EXPORT}/MEDS_cohort/labels/**/*.parquet").select(
                "subject_id", "prediction_time", "boolean_value")
            arr = np.load(f"{EXPORT}/metrics_{scfg['sample_size']}/xgboost/features_{QUANTILE}.npy",
                          allow_pickle=True)
            export_dir, outcomes_dir, meds_cohort_dir = init_dirs(scfg["task"], index, root=OUTPUT)
            events = pl.scan_parquet(f"{EXPORT}/MEDS_cohort/data/**/*.parquet",
                                     low_memory=True).collect(engine="streaming")
            n0 = len(events)
            events = events.filter(
                pl.col("code").map_elements(clean_xgb_feature_name, return_dtype=pl.Utf8).is_in(arr))
            print(f"  events {n0} -> {len(events)}", flush=True)
            events = events.join(outcomes, on="subject_id", how="inner")
            (_, _, split_l) = create_meds_cohort(events, orig_dir="MEDS_cohort", output_dir=meds_cohort_dir,
                                                 columns=["subject_id", "code", "time", "numeric_value"])
            joblib.dump(value=split_l.sort("subject_id")["boolean_value"].to_numpy(),
                        filename=f"{outcomes_dir}/outcomes_meds_TS_{scfg['sample_size']}_{index}.joblib")
            process_codes(input_parquet=f"{meds_cohort_dir}/metadata/codes.parquet",
                          output_dir=f"{meds_cohort_dir}/mimic_external_codes", prefix_map=PREFIX_MAP)
            _mark(marker)


def convert_step(config, src, modes):
    """3.5) Convert task samples into MEDS-KG with meds2rdf, one output tree per
    semantic mode: <src>-<mode>/<task>/meds_<n>_<k>/*.nt (as in the notebook)."""
    from meds2rdf import Config, MEDSSchema, MedsRDFConverter, NTriplesSink, SemanticMode

    for mode in modes:
        SM = SemanticMode[mode.upper()]
        for group_name, scfg in iter_tasks(config):
            for index in range(scfg["num_of_samples"]):
                meds_cohort_dir = f"{src}/{scfg['task']}/meds/{index}/MEDS_cohort"
                export_dir = f"{src}-{SM.name.lower()}/{scfg['task']}"
                out = Path(f"{export_dir}/meds_{scfg['sample_size']}_{index}")
                if _done(out):
                    continue
                print(f"[convert {SM.name}] {src} {scfg['task']} {index}", flush=True)
                shutil.rmtree(out, ignore_errors=True)
                os.makedirs(export_dir, exist_ok=True)
                MedsRDFConverter(meds_cohort_dir).convert(
                    sink=NTriplesSink(out, gzip_mode=False),
                    cfg=Config(schemas={MEDSSchema.CODES}, mode=SM))
                _mark(out)


def averages_step(config, exp):
    """3.6) Compute Tabular AVGs on filtered dataset."""
    from utils.tabular import aggregate_task, format_row

    for group_name, experiments in config["experiments"].items():
        for e in experiments:
            print(f"Task: {e['task']}")
            format_row(aggregate_task(e, results_dir=Path(exp), model_type="xgboost"))


def main():
    global QUANTILE
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["shap", "filter", "convert", "averages"])
    p.add_argument("--exp", default="exp-1k")
    p.add_argument("--src", help="convert: MEDS tree to convert (exp-1k or exp-1k-0.9)")
    p.add_argument("--modes", nargs="+", default=["base", "partial", "full"])
    p.add_argument("--config", default=str(ARTICLE))
    p.add_argument("--quantile", type=float, default=0.9,
                   help="SHAP retention quantile for shap/filter (default 0.9 = top 10%%); "
                        "added 2026-11-30 for the threshold sweep")
    a = p.parse_args()
    QUANTILE = a.quantile
    a.config = str(Path(a.config).resolve())
    enter_data_root()
    with open(a.config) as f:
        config = yaml.safe_load(f)
    if a.step == "shap":
        shap_step(config, a.exp)
    elif a.step == "filter":
        filter_step(config, a.exp)
    elif a.step == "convert":
        convert_step(config, a.src, a.modes)
    else:
        averages_step(config, a.exp)


if __name__ == "__main__":
    main()
