"""Step 4: tabular features and baselines (Logistic Regression, Random Forest, XGBoost).

For every subsample, builds the patient-level feature matrix (metrics_<n>/X.joblib, used by the
SHAP selection) and evaluates the three models with stratified 10-fold cross-validation,
recording duration and CodeCarbon emissions (costs_per_fold.csv).

    python prep/mimic/tabular_models.py [--exp exp-1k]          # entire cohorts
    python prep/mimic/tabular_models.py --exp exp-1k-0.9        # top-10% cohorts (cost tables)

Resumable: a subsample whose metrics_<n>/X.joblib exists is skipped. Runs in its own process
(scanning the full MEDS dataset retains about 15 GB in the sampling step).
"""

import argparse
import shutil
from pathlib import Path

import joblib
import yaml

from paths import ARTICLE, enter_data_root
from utils.tabular import run_tabulars_models

CLASSES = ["FALSE", "TRUE"]


def iter_tasks(config):
    for group_name, experiments in config["experiments"].items():
        for scfg in experiments:
            yield group_name, scfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="exp-1k")
    p.add_argument("--config", default=str(ARTICLE))
    args = p.parse_args()
    args.config = str(Path(args.config).resolve())
    enter_data_root()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    for group_name, scfg in iter_tasks(config):
        task, n = scfg["task"], scfg["sample_size"]
        labels = f"{args.exp}/{task}/labels"
        for i in range(scfg["num_of_samples"]):
            export_dir = f"{args.exp}/{task}/meds/{i}"
            out = Path(f"{export_dir}/metrics_{n}")
            if (out / "X.joblib").exists():
                print(f"skip {task} {i} (done)", flush=True)
                continue
            shutil.rmtree(out, ignore_errors=True)
            print(f"\n=== {group_name} / {task} / subsample {i} ===", flush=True)

            X, y = run_tabulars_models(
                meds_root=f"{export_dir}/MEDS_cohort",
                classes=CLASSES,
                outcomes_path=f"{labels}/outcomes_meds_TS_{n}_{i}.joblib",
                result_dir=str(out),
                save_model=True,
            )
            joblib.dump(X.columns.to_list(), out / "feature_names.joblib")
            joblib.dump(X, out / "X.joblib")  # written last: marks the subsample as done


if __name__ == "__main__":
    main()
