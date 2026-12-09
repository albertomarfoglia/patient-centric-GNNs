"""Locations shared by the MIMIC-IV preparation scripts.

Every script works inside the MIMIC-IV data directory, which holds the MEDS dataset
(MEDS_cohort/), the task cohorts (exp-1k/), the SHAP-filtered cohorts and graphs
(exp-1k-0.9*/, exp-1k-nested*/) and the private cohort manifest (cohort_manifest/).
It is <repo>/data/mimic unless the environment variable MIMIC_DATA points elsewhere.
Paths inside that directory are relative, as in the runs reported in the article.
"""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TASKS = HERE / "tasks"                       # ACES task definitions
COHORTS = HERE / "cohorts"                   # cohort settings (sample size, window, aggregation)
ARTICLE = COHORTS / "article.yaml"           # the 11 tasks of the article
SENSITIVITY = COHORTS / "sensitivity.yaml"   # label-proximity sensitivity cohort
FOLDS = REPO / "folds"                       # shared fold files (python -m pcgnn folds)


def data_root() -> Path:
    return Path(os.environ.get("MIMIC_DATA", REPO / "data" / "mimic")).resolve()


def enter_data_root() -> Path:
    """Change into the MIMIC-IV data directory (resolve relative arguments before calling)."""
    root = data_root()
    if not root.is_dir():
        raise SystemExit(f"MIMIC-IV data directory not found: {root} (create it or set MIMIC_DATA)")
    os.chdir(root)
    return root


def sample_size(task: str) -> int:
    """Patients per subsample of ``task`` in the cohort settings (1000 for tasks derived from
    another cohort, such as the _noeol check)."""
    import yaml
    for cfg in (ARTICLE, SENSITIVITY):
        for group in yaml.safe_load(cfg.read_text())["experiments"].values():
            for t in group:
                if t["task"] == task:
                    return int(t["sample_size"])
    return 1000
