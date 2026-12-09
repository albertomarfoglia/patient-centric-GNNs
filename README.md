# Patient-Centric GNNs

Code for the graph-learning experiments of the MEDS-OWL article (Marfoglia et al., *Clinical Data
Goes MEDS? Let's OWL make sense of it*, [arXiv:2601.04164](https://arxiv.org/abs/2601.04164)).
This repository covers the whole pipeline in the article:

```
raw data ──ETL──▶ MEDS ──ACES──▶ task labels ──▶ task cohorts ──SHAP selection──▶ MEDS-RDF graphs ──▶ RGCN2+Lit
                     │                               └──▶ tabular baselines (LR, RF, XGBoost)
                     └──meds2rdf──▶ MEDS-RDF ──▶ round-trip fidelity and scalability (Table 2)
```

Datasets: MIMIC-IV (11 prediction tasks), NEUROVASC (synthetic stroke cohort), and eICU and NWICU
(round trip only). The MEDS → RDF conversion uses [meds2rdf](https://github.com/TeamHeKA/meds2rdf)
and the [MEDS-OWL ontology](https://github.com/TeamHeKA/meds-ontology).

## Contents

- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data](#data)
- [Reproducing the article](#reproducing-the-article)
- [Running other configurations](#running-other-configurations)
- [Reproducibility notes](#reproducibility-notes)
- [Tests](#tests)

## Repository layout

```text
pcgnn/                 RGCN2+Lit runner for MIMIC-IV (the model of the article)
  config.py              every option, with its meaning (model, training, literal encoding, ...)
  preprocess.py          RDF graph -> node, relation and literal arrays (cached)
  model.py, train.py     RGCN2+Lit (and a GCN control), training with early stopping
  runner.py, scheduler.py  grid runs, one worker per GPU, provenance, CodeCarbon
  nested.py              runs with SHAP selection nested in each training fold
experiments/           experiment specs of pcgnn (YAML) and the NEUROVASC entry point
  mimic_final.yaml       final grid of the article (11 tasks)
  mimic_sensitivity.yaml label-proximity sensitivity cohorts
  neurovasc_seeded.py    NEUROVASC RGCN2+Lit runs, 10 seeds per schema
legacy/                first-submission training pipeline, used for NEUROVASC only
prep/                  data preparation
  mimic/                 MEDS ETL, ACES tasks, cohorts, tabular baselines, SHAP selection, RDF conversion
  neurovasc/             synthetic cohort -> MEDS -> MEDS-RDF, tabular baselines
  eicu/, nwicu/          MEDS ETL (round trip only)
  round_trip/            round-trip fidelity and scalability (Table 2)
paper/                 tables and analyses of the article and the Supplement
scripts/               driver scripts: the steps of the article, in order (01-07)
environments/          package versions of the five Python environments
tests/                 unit tests of pcgnn
```

Generated files are not versioned: `data/` (datasets, cohorts, graphs, tabular results),
`runs/` (RGCN results), `cache/` (preprocessed graphs), `folds/`, `processed_data/` and
`results/` (NEUROVASC), `paper/output/`.

## Installation

The pipeline uses five Python environments, because the MEDS ETL tools, ACES, meds2rdf and
PyTorch Geometric pin incompatible versions of the same packages. Each file in `environments/`
lists the versions used for the article.

| Environment | File | Python | Used for |
|---|---|---|---|
| `meds-etl` | `environments/meds-etl.txt` | 3.11 | raw data → MEDS (MIMIC-IV, eICU, NWICU) |
| `prep` | `environments/prep.txt` | 3.12 | ACES labels, cohorts, tabular baselines, SHAP selection, NEUROVASC MEDS |
| `meds2rdf` | `environments/meds2rdf.txt` | 3.12 | MEDS → MEDS-RDF with meds2rdf v2.0.0; SHACL check |
| `meds2rdf-table2` | `environments/meds2rdf-table2.txt` | 3.12 | round-trip fidelity of Table 2 (meds2rdf commit 86e39ff) |
| `gnn` | `environments/gnn.txt` | 3.11 | RGCN runs (`pcgnn`), NEUROVASC (`legacy/`), `paper/`, tests |

```bash
git clone https://github.com/albertomarfoglia/patient-centric-GNNs.git
cd patient-centric-GNNs
python3.11 -m venv ~/envs/gnn && ~/envs/gnn/bin/pip install -r environments/gnn.txt \
    --extra-index-url https://download.pytorch.org/whl/cu121
# likewise for the other four environments
export PY_ETL=~/envs/meds-etl/bin/python PY_PREP=~/envs/prep/bin/python \
       PY_RDF=~/envs/meds2rdf/bin/python PY_TABLE2=~/envs/meds2rdf-table2/bin/python \
       PY_GNN=~/envs/gnn/bin/python
```

The driver scripts read these `PY_*` variables (`scripts/env.sh`). The RGCN runs need a CUDA GPU.
The text encoder [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
is downloaded on first use.

## Data

Each dataset has its own data directory. The default is under `data/`; an environment variable
can point elsewhere. A symbolic link also works.

| Dataset | Directory (variable) | Access |
|---|---|---|
| MIMIC-IV 2.2 | `data/mimic` (`MIMIC_DATA`) | [credentialed, PhysioNet](https://physionet.org/content/mimiciv/) |
| NEUROVASC | `data/neurovasc` (`NEUROVASC_DATA`) | open: synthetic, downloaded by `prep/neurovasc/prepare.py` |
| eICU-CRD | `data/eicu` (`EICU_DATA`) | [credentialed, PhysioNet](https://physionet.org/content/eicu-crd/) |
| NWICU | `data/nwicu` (`NWICU_DATA`) | [credentialed, PhysioNet](https://physionet.org/content/nwicu-northwestern-icu/) |
| round-trip samples | `data/round_trip` (`ROUND_TRIP_DATA`) | written by `prep/round_trip/round_trip.py` |

The ETL scripts download the raw data when called with `True`. PhysioNet credentials are read from
`DATASET_DOWNLOAD_USERNAME` and `DATASET_DOWNLOAD_PASSWORD`. The label-proximity audit downloads two
dictionaries of the open MIMIC-IV demo into `data/mimic_demo_dict/`.

Inside `data/mimic`, the scripts write:

| Path | Content | Written by |
|---|---|---|
| `MEDS_cohort/` | MEDS dataset and ACES labels (`labels/<task>/`) | `meds_etl.sh`, `aces_labels.sh` |
| `exp-1k/<task>/` | 5 subsamples per task (`meds/<s>/MEDS_cohort`, labels, tabular results in `metrics_<n>/`) | `sample_cohorts.py`, `tabular_models.py` |
| `exp-1k-0.9/<task>/` | the same cohorts after non-nested top-10% SHAP selection | `pipeline_steps.py shap/filter` |
| `exp-1k[-0.9]-<schema>/<task>/meds_<n>_<s>/` | MEDS-RDF graphs (Base, Partial, Full) | `pipeline_steps.py convert` |
| `exp-1k-nested[-<q>]/<task>/meds/<s>/fold<k>/` | nested selection: selected codes, filtered cohort, XGBoost, RF, LR | `nested_selection.py`, `nested_baselines.py` |
| `exp-1k-nested[-<q>]-<schema>/<task>/meds_<n>_<s>_fold<k>/` | graphs of the nested cohorts | `convert_nested.py` |

## Reproducing the article

The scripts in `scripts/` run every step of the article, in order. Each step skips work that is
already done, so a script can be restarted after an interruption.

```bash
bash scripts/01_mimic_cohorts.sh                       # MEDS, labels, cohorts, tabular, SHAP, graphs, folds
GPUS=0,1 bash scripts/02_mimic_final_grid.sh           # RGCN2+Lit final grid (275 runs)
CUDA_VISIBLE_DEVICES=0 bash scripts/03_mimic_nested.sh all     # nested selection, 11 tasks + 2 checks
CUDA_VISIBLE_DEVICES=0 bash scripts/04_mimic_ablation.sh       # ablations on first-24h in-hospital mortality
CUDA_VISIBLE_DEVICES=0 bash scripts/05_neurovasc.sh            # NEUROVASC
bash scripts/06_round_trip.sh                          # Table 2
bash scripts/07_paper.sh                               # tables -> paper/output/
```

`03_mimic_nested.sh` accepts task names, so several GPUs can each run different tasks, e.g.
`CUDA_VISIBLE_DEVICES=1 bash scripts/03_mimic_nested.sh readmission_30d`.

### MIMIC-IV pipeline

1. **MEDS dataset**: `prep/mimic/meds_etl.sh` runs the [MIMIC-IV MEDS ETL](https://github.com/Medical-Event-Data-Standard/MIMIC_IV_MEDS).
2. **Labels**: `prep/mimic/aces_labels.sh` runs [ACES](https://github.com/justin13601/ACES) on the task definitions in `prep/mimic/tasks/`.
3. **Cohorts**: `prep/mimic/sample_cohorts.py` takes the settings of each task from `prep/mimic/cohorts/article.yaml`. For each task it draws 5 subsamples of 1,000 patients (886 for myocardial infarction), balanced between the classes, with seed 1234. It also restricts events to the input window and aggregates numeric values.
4. **Tabular features and baselines**: `prep/mimic/tabular_models.py` builds the patient-by-code feature matrix and runs LR, RF and XGBoost with CodeCarbon. `fix_emissions_country.py` recomputes the emissions with the Italian grid intensity (see [Reproducibility notes](#reproducibility-notes)).
5. **Non-nested selection and graphs** (final grid: rows without selection and computational cost): `prep/mimic/pipeline_steps.py` with the steps `shap` (top 10% of codes by mean |SHAP| of XGBoost), `filter`, and `convert` (meds2rdf v2.0.0, Base/Partial/Full). `topup_cohort.py` replaces patients left without any selected event.
6. **Folds**: `python -m pcgnn folds experiments/mimic_final.yaml` writes the 10-fold splits (seed 77) shared by every model.
7. **Final grid**: `python -m pcgnn run experiments/mimic_final.yaml`.
8. **Nested selection** (the predictive results of the article):
   - `prep/mimic/nested_selection.py` repeats the SHAP selection within each training fold and evaluates XGBoost;
   - `nested_baselines.py` evaluates RF and LR;
   - `convert_nested.py` builds the graphs;
   - `python -m pcgnn.nested` trains RGCN2+Lit, one model per fold.

   The test patients of a fold never take part in its selection.
9. **Sensitivity checks** (label-proximal codes):
   - `build_noeol_task.py`: 30-day mortality without end-of-life codes;
   - `cohorts/sensitivity.yaml`: CKD without prior CKD diagnoses.

### Where each result comes from

| Result | Produced by | Inputs |
|---|---|---|
| Table 2, fidelity | `prep/round_trip/round_trip.py evaluate` + `table` | `data/round_trip` |
| Table 2, scalability | `prep/round_trip/round_trip.py scalability` | complete MEDS datasets |
| Table 3 (ablation), Table 4 (schemas vs XGBoost), Tables S8-S12, S17-S20, `numbers.json` | `paper/build_tables.py` | `runs/mimic_final`, `runs/mimic_nested*`, `data/mimic/exp-1k-nested`, NEUROVASC results |
| Table S7 (SHACL vs round trip) | `paper/shacl_check.py A` and `B` | round-trip graphs of meds2rdf v2.0.0 |
| Table S13 (threshold confirmation) | `paper/nested_summary.py`, then `paper/supp_threshold.py` | `runs/mimic_nested`, `runs/mimic_nested_q0.95` |
| Table S14 (learnable code vectors) | `paper/nested_summary.py`, then `paper/supp_learnable.py` | `runs/mimic_nested_learnable_code` |
| Tables S15-S16 (label-proximal codes) | `paper/label_proximity.py`, `paper/nested_summary.py` | `data/mimic/exp-1k-nested` |
| Figure 4 (SHAP summary) | SHAP step of `pipeline_steps.py` | `data/mimic/exp-1k/<task>/meds/<s>/metrics_<n>/xgboost/shap_summary.png` |

`paper/label_proximity/selected_codes_top10.csv` lists every code retained by the nested selection
for each task. The Supplement refers to this file; it has no patient-level data.

### NEUROVASC

`prep/neurovasc/prepare.py` downloads the synthetic cohort (10,000 patients) from
[TeamHeKA/neurovasc](https://github.com/TeamHeKA/neurovasc) at a fixed commit and converts it to
MEDS and then to MEDS-RDF.

`experiments/neurovasc_seeded.py` trains RGCN2+Lit with the first-submission pipeline (`legacy/`)
for seeds 0–9.

`prep/neurovasc/tabular_rgcn_folds.py` evaluates the tabular baselines on the same test folds.

## Running other configurations

### Grid experiments with `pcgnn`

A spec in `experiments/` declares a grid: tasks × schemas × prunings × subsamples × variants.
`pcgnn` records every result together with its settings, code version and packages, and never
overwrites a run whose settings changed.

```bash
python -m pcgnn list      experiments/my_spec.yaml       # runs of the grid
python -m pcgnn run       experiments/my_spec.yaml --gpus 0,1 [--filter REGEX]
python -m pcgnn status    experiments/my_spec.yaml
python -m pcgnn summarize experiments/my_spec.yaml       # mean and SD over folds and subsamples
```

To test a setting, copy `experiments/mimic_final.yaml` under a new `name` and add variants:

```yaml
variants:
  scaled_no_time: {features: {literal_mode: scaled_no_time}}          # the article
  relative_time:  {features: {literal_mode: scaled_relative}}
  no_text:        {features: {literal_mode: scaled_no_time, include_text: false}}
  learnable:      {features: {literal_mode: scaled_no_time}, model: {embeddings: learnable_code}}
  three_layers:   {features: {literal_mode: scaled_no_time}, model: {num_layers: 3}}
```

The main options are listed below. `pcgnn/config.py` documents every option.

| Option | Values |
|---|---|
| `model.name` | `rgcn_lit` (article), `gcn_lit` (GCN without relation types, control) |
| `model.embeddings` | `fixed_random` (article), `learnable_code`, `learnable_node`, `fixed_random_zero_patient` |
| `model.num_layers`, `num_bases`, `embed_dim`, `hidden_dim`, `dropout` | architecture |
| `features.literal_mode` | `scaled_no_time` (article), `scaled_relative`, `separate`, `separate_scaled`, `legacy_shared`, `scaled_no_time_patient[_static\|_count]` (patient-level features) |
| `features.include_text`, `text_model`, `text_mode` | literal text encoding |
| `train.lr`, `weight_decay`, `max_epochs`, `patience` | training |
| `evaluation.folds`, `split_seed` | cross-validation |
| `costs.track_emissions`, `country_iso_code` | CodeCarbon |

`experiments/README.md` describes the spec format and the content of a run directory.

### Nested-selection runs

`python -m pcgnn.nested` takes the settings of the final grid and accepts:

| Option | Effect | Output |
|---|---|---|
| `--schema base\|partial\|full` | MEDS-RDF variant | `runs/mimic_nested/` |
| `--embeddings learnable_code` | learnable code-node vectors | `runs/mimic_nested_learnable_code/` |
| `--quantile 0.95` | other SHAP threshold (run `nested_selection.py` and `convert_nested.py` with the same `--quantile` first) | `runs/mimic_nested_q0.95/` |
| `--variant V` | one change from `VARIANTS` in `pcgnn/nested.py`: `reltime`, `no_text`, `layers3-5`, `bases4/16`, `patient`, `gcn`, `gcn_patient` | `runs/mimic_nested_variants/V/` |
| `--lr` | learning rate (required by the GCN variants) | |
| `--subsamples`, `--folds` | a subset of the 50 folds | |

`patient`, `gcn` and `gcn_patient` are controls that are not reported in the article. They add
patient-level features (age, sex, number of events) to the patient node, or replace the RGCN with a
GCN that ignores relation types.

### Other tasks, cohorts and thresholds

- **New task**:
  1. Add an ACES definition to `prep/mimic/tasks/` and an entry to a cohort file like `prep/mimic/cohorts/article.yaml`.
  2. Run steps 2–6 with `--config <file>`.
  3. Add the task to a spec.
- **Cohort size or number of subsamples**: `sample_size` and `num_of_samples` in the cohort file. Set the same `num_patients` and `subsamples` in the spec.
- **SHAP threshold**: `--quantile` of `pipeline_steps.py` (non-nested) or `nested_selection.py` (nested); 0.9 keeps the top 10%.
- **Round trip on another MEDS dataset**: put it in `data/<name>/MEDS_cohort` and add its name to `DATASETS` in `prep/round_trip/round_trip.py`.

## Reproducibility notes

- **Exact cohorts.** The cohort draw is deterministic, but the re-indexing of patient ids (0..n−1)
  depends on the order of a streaming join, so `sample_cohorts.py` can assign different ids from
  the article's. `build_cohort_manifest.py` records the original MIMIC-IV `subject_id` of every
  patient; `rebuild_from_manifest.py` rebuilds the article's cohorts exactly from it. The manifest
  holds credentialed identifiers, so it is not distributed.
- **Round-trip samples.** Table 2 used samples drawn without a seed. `round_trip.py sample` now uses
  fixed seeds, so new samples differ from the article's. The original samples come from credentialed
  datasets, so they are not distributed.
- **meds2rdf versions.** The graphs used for learning were built with meds2rdf v2.0.0. Table 2 was
  computed with commit 86e39ff, a pre-release of v2 (environment `meds2rdf-table2`). v2.0.0 gives the
  same results, except for a lower `text_value` fidelity on the real-world datasets.
- **GPU nondeterminism.** Repeated RGCN runs agree closely but not bit for bit, because some GPU
  operations are not deterministic. In a full replicate, the mean Macro-F1 moved by
  less than 0.001 and no table value by more than 0.01.
- **Costs.** Durations, emissions and inference times depend on the machine and its load. CodeCarbon
  geolocates the host; the RGCN runs set the country to Italy (`costs.country_iso_code`), and
  `fix_emissions_country.py` applies the same intensity to the tabular baselines.
- **Provenance.** Each run directory stores its settings and their hash, the git commit and
  uncommitted changes, the package versions and the GPU.

## Tests

```bash
python -m pytest tests/
```

## References

- Marfoglia, A. et al. (2026). *Clinical Data Goes MEDS? Let's OWL make sense of it.* [arXiv:2601.04164](https://arxiv.org/abs/2601.04164)
- [meds2rdf](https://github.com/TeamHeKA/meds2rdf) · [MEDS-OWL ontology](https://github.com/TeamHeKA/meds-ontology)
- Jhee, J. H. et al. (2025). *Predicting Clinical Outcomes from Patient Care Pathways Represented with Temporal Knowledge Graphs.* [doi:10.1007/978-3-031-94575-5_16](https://doi.org/10.1007/978-3-031-94575-5_16)

## License

MIT License. See `LICENSE`.
