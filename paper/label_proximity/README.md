# Event types selected by SHAP-guided pruning (top 10%), per task

`selected_codes_top10.csv` lists every event type retained by SHAP-guided pruning (top 10% by mean absolute SHAP value of an XGBoost model fitted within each cross-validation fold) for the 11 MIMIC-IV tasks and the two sensitivity checks of the label-proximity audit (Supplementary Section "Label-Proximal Codes"):

- `post_hospital_discharge_mortality_30d_noeol`: 30-day post-discharge mortality without end-of-life codes (ICD-10 Z66, chart item 223758 "Code Status");
- `ckd_in_diabetics_within_5y_of_kidney_panel_noprior`: CKD onset, excluding patients with any CKD diagnosis before the prediction time.

The list is written by `paper/label_proximity.py` (to `paper/output/label_proximity/selected_codes_top10.csv`) from the nested-selection results; this copy is the one cited in the Supplement.

Columns:

| Column | Meaning |
|---|---|
| `task` | ACES task name |
| `code` | MEDS code (`_min`/`_max`: minimum/maximum of a numeric measurement in the input window) |
| `folds_selected_of_50` | number of the 50 folds (5 subsamples × 10 folds) in which the code was retained |
| `mean_shap_share` | share of the total SHAP importance, averaged over all 50 folds (0 where not retained) |
| `best_rank` | best importance rank across folds |
| `flagged_label_proximal` | code matched the label-proximity criteria fixed in advance for the task family |
| `description` | label from the open MIMIC-IV Clinical Database Demo v2.2 dictionaries (`d_items`, `d_icd_diagnoses`), where available; other codes can be looked up in the MIMIC-IV dictionaries |

The file contains aggregate code lists only, no patient-level data. Descriptions are derived from the MIMIC-IV Clinical Database Demo v2.2 (Johnson et al., PhysioNet), made available under the Open Data Commons Open Database License v1.0.
