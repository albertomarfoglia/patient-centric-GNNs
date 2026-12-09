# Shared settings of the driver scripts (sourced, not run).
#
# One Python interpreter per environment (environments/*.txt). Set these variables to the
# interpreters of your environments, e.g.
#   export PY_GNN=~/envs/gnn/bin/python PY_PREP=~/envs/prep/bin/python PY_RDF=~/envs/meds2rdf/bin/python
# Default: `python` on the PATH for all of them.
#   PY_ETL     environments/meds-etl.txt        raw data -> MEDS
#   PY_PREP    environments/prep.txt            ACES labels, cohorts, tabular models, SHAP
#   PY_RDF     environments/meds2rdf.txt        MEDS -> MEDS-RDF (meds2rdf v2.0.0), SHACL check
#   PY_TABLE2  environments/meds2rdf-table2.txt round-trip fidelity of Table 2 (meds2rdf 86e39ff)
#   PY_GNN     environments/gnn.txt             RGCN runs, NEUROVASC legacy pipeline, paper/
# Data directories (defaults under <repo>/data): MIMIC_DATA, NEUROVASC_DATA, EICU_DATA,
# NWICU_DATA, ROUND_TRIP_DATA. GPUS: comma-separated GPU ids for the RGCN runs (default 0).

set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY_ETL=${PY_ETL:-python}
PY_PREP=${PY_PREP:-python}
PY_RDF=${PY_RDF:-python}
PY_TABLE2=${PY_TABLE2:-python}
PY_GNN=${PY_GNN:-python}
GPUS=${GPUS:-0}
export HYDRA_FULL_ERROR=1

# The 11 MIMIC-IV tasks of the article and the two label-proximity sensitivity checks.
ARTICLE_TASKS=(
  first_24_in_hospital_mortality_v2 first_24_in_icu_mortality_v2
  first_48_in_hospital_mortality_v2 first_48_in_icu_mortality_v2
  first_48_in_icu_los_v2 first_48_in_hospital_los_v2
  post_hospital_discharge_mortality_1y post_hospital_discharge_mortality_30d
  readmission_30d myocardial_infarction_1-5y_phenotyping
  ckd_in_diabetics_within_5y_of_kidney_panel
)
SENSITIVITY_TASKS=(post_hospital_discharge_mortality_30d_noeol ckd_in_diabetics_within_5y_of_kidney_panel_noprior)
ABLATION_TASK=first_24_in_hospital_mortality_v2

step() { echo "[$(date '+%F %T')] $*"; }
