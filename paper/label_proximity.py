"""Label-proximity audit (Supplement, Section "Label-Proximal Codes", Tables S15-S16).

For each task it reads the event types kept by the nested SHAP selection (top 10%) in each of the
50 folds, flags the codes that are part of, or near-equivalent to, the label definition (criteria
fixed per task family in CRITERIA, before the timing check), and for each flagged code measures its
timing relative to the prediction time and its association with the label, in the cohorts the
models saw.

Inputs   data/mimic/exp-1k-nested/<task>/meds/<s>/fold<k>/
           shap_features_quantile_0.9.csv  (prep/mimic/nested_selection.py)
           MEDS_cohort/{data,labels}
         data/mimic/MEDS_cohort/metadata/codes.parquet (code descriptions)
         MIMIC-IV Clinical Database Demo v2.2 dictionaries (open data, ODbL 1.0; downloaded from
         PhysioNet into data/mimic_demo_dict/ on first use): icu/d_items, hosp/d_icd_diagnoses
Outputs  paper/output/label_proximity/
           selected_codes.csv       every selected code per task (folds, mean SHAP share, description, flag)
           flagged_codes.csv        flagged codes with timing and label association
           selected_codes_top10.csv public list: descriptions from the open demo dictionaries only
                                    (the tracked copy is paper/label_proximity/selected_codes_top10.csv)

    python paper/label_proximity.py
"""
import glob
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tables import MIMIC, OUT, ROOT, TASKS  # noqa: E402

NESTED = MIMIC / "exp-1k-nested"
DICT = ROOT / "data" / "mimic_demo_dict"
DEMO = "https://physionet.org/files/mimic-iv-demo/2.2/"
DICT_FILES = {"d_items.csv.gz": "icu/d_items.csv.gz", "d_icd_diagnoses.csv.gz": "hosp/d_icd_diagnoses.csv.gz"}
AUDIT = OUT / "label_proximity"
# article tasks, then the two sensitivity checks
ORDER = [k for k, _, _ in TASKS] + ["post_hospital_discharge_mortality_30d_noeol",
                                     "ckd_in_diabetics_within_5y_of_kidney_panel_noprior"]

MORT = ("post_hospital_discharge_mortality_30d", "post_hospital_discharge_mortality_1y", "first_24_in_hospital_mortality_v2", "first_24_in_icu_mortality_v2", "first_48_in_hospital_mortality_v2",
        "first_48_in_icu_mortality_v2", "post_hospital_discharge_mortality_30d_noeol")
NEVER = r"(?!x)x"  # no description pattern for this task
EOL = (r"DIAGNOSIS//ICD//10//Z66$|DIAGNOSIS//ICD//10//Z515|DIAGNOSIS//ICD//9//V4986|DIAGNOSIS//ICD//9//V667"
       r"|HOSPICE|DIED|MEDS_DEATH|COMFORT|PALLIATIVE")
EOL_DESC = r"do not resuscitate|palliative|hospice|comfort care|code status|withdraw"
CRITERIA = {
    **{t: ("end-of-life / goals-of-care, death or discharge-to-hospice codes", EOL, EOL_DESC) for t in MORT},
    "ckd_in_diabetics_within_5y_of_kidney_panel": (
        "kidney disease diagnoses (CKD, AKI, kidney failure, dialysis, hypertensive or diabetic kidney disease), "
        "kidney-function labs (creatinine, eGFR, urea nitrogen, urine albumin/protein, cystatin C)",
        r"DIAGNOSIS//ICD//10//(N1[789]|Z992|Z49|I1[23]|E1[0-3]2|R80)|DIAGNOSIS//ICD//9//(58[4-6]|40[34]|2504|V451|V56)"
        r"|LAB//(50912|50920|51770|52026|53176|51006)//",
        r"kidney|renal|glomerular|creatinine|urea nitrogen|albumin/creatinine|microalbumin|cystatin|dialysis|proteinuria"),
    "myocardial_infarction_1-5y_phenotyping": (
        "ischaemic heart disease diagnoses and cardiac-injury markers (troponin, CK-MB)",
        r"DIAGNOSIS//ICD//10//I2[0-5]|DIAGNOSIS//ICD//9//41[0-4]|LAB//(51002|51003|52642|50911)//",
        r"troponin|creatine kinase, mb|ck-mb|myocardial infarction|coronary|angina"),
    "readmission_30d": ("hospital admission codes (the label is a new admission)", r"HOSPITAL_ADMISSION", NEVER),
    "first_48_in_hospital_los_v2": ("discharge codes (the label is the length of the stay)", r"HOSPITAL_DISCHARGE|TRANSFER_TO//discharge", NEVER),
    "first_48_in_icu_los_v2": ("ICU discharge / transfer-out codes (the label is the length of the ICU stay)",
                               r"ICU_DISCHARGE|TRANSFER_TO//discharge|HOSPITAL_DISCHARGE", NEVER),
}
CRITERIA["ckd_in_diabetics_within_5y_of_kidney_panel_noprior"] = CRITERIA["ckd_in_diabetics_within_5y_of_kidney_panel"]


def clean(c):
    c = re.sub(r"[\[\]<>]", "", c).replace("//", "_")
    return c.strip("_")


def descriptions(meds=True):
    """code -> description: MEDS metadata first (if meds), then the open demo dictionaries."""
    DICT.mkdir(parents=True, exist_ok=True)
    for f, url in DICT_FILES.items():
        if not (DICT / f).exists():
            urllib.request.urlretrieve(DEMO + url, DICT / f)
    desc = {}
    if meds:
        d = pl.read_parquet(MIMIC / "MEDS_cohort/metadata/codes.parquet").select("code", "description").to_pandas()
        desc = dict(zip(d.code, d.description))
    items = pd.read_csv(DICT / "d_items.csv.gz")
    item = dict(zip(items.itemid.astype(str), items.label))
    icd = pd.read_csv(DICT / "d_icd_diagnoses.csv.gz", dtype=str)
    icdd = {(r.icd_version, r.icd_code): r.long_title for r in icd.itertuples()}

    def describe(code):
        base = re.sub(r"_(min|max)$", "", code)
        if base in desc and isinstance(desc[base], str):
            return desc[base]
        m = re.match(r"LAB//(\d+)//", base)
        if m and m[1] in item:
            return item[m[1]]
        m = re.match(r"DIAGNOSIS//ICD//(9|10)//(\w+)", base)
        if m and (m[1], m[2]) in icdd:
            return icdd[(m[1], m[2])]
        return ""
    return describe


def main():
    describe = descriptions()
    sel, flagged = [], []
    for task in [t for t in ORDER if (NESTED / t).is_dir()]:
        what, rx, rxd = CRITERIA[task]
        rows = []
        for f in glob.glob(str(NESTED / task / "meds/*/fold*/shap_features_quantile_0.9.csv")):
            s, k = re.search(r"/meds/(\d)/fold(\d)/", f).groups()
            x = pd.read_csv(f)
            x["share"] = x.importance / x.importance.sum()
            rows.append(x.assign(s=int(s), k=int(k)))
        x = pd.concat(rows)
        assert x.groupby(["s", "k"]).ngroups == 50, task
        # feature name -> MEDS code, from the cohorts the models saw (one fold per subsample is enough for names)
        names = {}
        for s in range(5):
            for k in range(10):
                d = NESTED / task / f"meds/{s}/fold{k}/MEDS_cohort/data"
                for c in pl.read_parquet(str(d / "*/*.parquet"), columns=["code"]).unique()["code"]:
                    names[clean(c)] = c
        x["code"] = x.feature.map(names)
        assert x.code.notna().all(), x[x.code.isna()].feature.unique()[:5]
        a = (x.groupby("code").agg(folds=("k", "size"), share=("share", "mean"), best_rank=("rank", "min"))
             .reset_index().sort_values("share", ascending=False))
        a["share"] = a.share * a.folds / 50          # mean share over all 50 folds (0 where not selected)
        a["description"] = [describe(c) for c in a.code]
        a["flag"] = [bool(re.search(rx, c)) or bool(re.search(rxd, dsc or "", re.I)) for c, dsc in zip(a.code, a.description)]
        a.insert(0, "task", task)
        sel.append(a)
        # timing and label association of each flagged code, in the data the models saw
        for code in a[a.flag].code:
            base = re.sub(r"_(min|max)$", "", code)
            dt, have, lab = [], [], []
            for s in range(5):
                fold = next(int(k) for k in x[(x.s == s) & (x.code == code)].k) if ((x.s == s) & (x.code == code)).any() else None
                if fold is None:
                    continue
                d = NESTED / task / f"meds/{s}/fold{fold}/MEDS_cohort"
                ev = pl.read_parquet(str(d / "data/*/*.parquet")).filter(pl.col("code") == code)
                lb = pl.read_parquet(str(d / "labels/*/*.parquet"))
                j = ev.join(lb, on="subject_id")
                dt += (j.filter(pl.col("time").is_not_null())
                       .select(((pl.col("prediction_time") - pl.col("time")).dt.total_seconds() / 3600).alias("h"))["h"].to_list())
                pts = set(j["subject_id"].to_list())
                lb = lb.to_pandas()
                have += [lb.subject_id.isin(pts).mean()]
                lab += [(lb[lb.subject_id.isin(pts)].boolean_value.mean(), lb[~lb.subject_id.isin(pts)].boolean_value.mean())]
            dt = np.array(dt)
            r = a[a.code == code].iloc[0]
            flagged.append(dict(task=task, code=code, description=r.description, folds=r.folds, share=r.share, best_rank=r.best_rank,
                                patients_with_code=np.mean(have) if have else np.nan,
                                label_rate_with=np.nanmean([l[0] for l in lab]) if lab else np.nan,
                                label_rate_without=np.nanmean([l[1] for l in lab]) if lab else np.nan,
                                n_timed_events=len(dt),
                                at_prediction_time=(np.abs(dt) < 1 / 60).mean() if len(dt) else np.nan,
                                within_24h_before=((dt >= 0) & (dt <= 24)).mean() if len(dt) else np.nan,
                                median_hours_before=np.median(dt) if len(dt) else np.nan,
                                after_prediction_time=(dt < -1 / 60).mean() if len(dt) else np.nan))
    sel = pd.concat(sel)
    AUDIT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(AUDIT / "selected_codes.csv", index=False)
    fl = pd.DataFrame(flagged)
    fl.to_csv(AUDIT / "flagged_codes.csv", index=False)
    public = descriptions(meds=False)
    pub = sel.sort_values("share", ascending=False, kind="stable")
    pub = pd.concat([pub[pub.task == t] for t in ORDER])
    pd.DataFrame({"task": pub.task, "code": pub.code, "folds_selected_of_50": pub.folds,
                  "mean_shap_share": pub.share.round(5), "best_rank": pub.best_rank,
                  "flagged_label_proximal": pub.flag, "description": [public(c) for c in pub.code]}
                 ).to_csv(AUDIT / "selected_codes_top10.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(fl.drop(columns=["n_timed_events"]).round(3).to_string(index=False))
    print("\nselected codes per task:", sel.groupby("task").size().to_dict())
    print("flagged codes per task:", sel[sel.flag].groupby("task").size().to_dict())
    print("SHAP share of flagged codes per task:", sel[sel.flag].groupby("task").share.sum().round(3).to_dict())


if __name__ == "__main__":
    main()
