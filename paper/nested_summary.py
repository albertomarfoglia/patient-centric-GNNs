"""Per-fold results of the nested-selection runs, collected in one table.

For each task, subsample s (0-4) and fold k (0-9) it reads Macro-F1 and AUC of
  - RGCN2+Lit, Base/Partial/Full, fixed random node vectors   runs/mimic_nested
  - the same with learnable code-node vectors                 runs/mimic_nested_learnable_code
  - RGCN2+Lit Full with the top-5% threshold                  runs/mimic_nested_q0.95
  - XGBoost, random forest, logistic regression               data/mimic/exp-1k-nested/<task>/meds/<s>/fold<k>/
and writes paper/output/nested_results.csv, which feeds supp_threshold.py (Table S13),
supp_learnable.py (Table S14) and the sensitivity checks of Table S16. A Markdown summary
(paper/output/nested_results.md) gives the sensitivity checks and the threshold confirmation.

Missing runs give NaN. Paired t-tests are over subsample means (fold scores averaged within a
subsample), per task, or over task x subsample pairs when pooled.

    python paper/nested_summary.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tables import MIMIC, OUT, ROOT, TASKS  # noqa: E402
from pcgnn.metrics import fold_metrics  # noqa: E402

ARTICLE = [k for k, _, _ in TASKS]
# sensitivity checks (Table S16): original task -> variant
SENS = {"post_hospital_discharge_mortality_30d": "post_hospital_discharge_mortality_30d_noeol",
        "ckd_in_diabetics_within_5y_of_kidney_panel": "ckd_in_diabetics_within_5y_of_kidney_panel_noprior"}
# threshold: tasks used to choose it, and the pre-specified confirmation tasks
DEV = ["first_24_in_hospital_mortality_v2", "readmission_30d", "ckd_in_diabetics_within_5y_of_kidney_panel"]
CONF = [k for k in ARTICLE if k not in DEV]


def get(df, n, sc):
    return float(df[(df.metric == n) & (df.scope == sc)].value.iloc[0])


def rgcn(root, t, sch, s, k):
    d = ROOT / root / f"{t}__{sch}__nested__s{s}__fold{k}"
    if not (d / "done").exists():
        return np.nan, np.nan
    m = pd.read_csv(d / "metrics.csv")
    return get(m, "f1", "macro"), get(m, "auc", "positive")


def tab(t, s, k, model):
    d = MIMIC / "exp-1k-nested" / t / "meds" / str(s) / f"fold{k}" / model
    if not (d / "y_prob.npy").exists():
        return np.nan, np.nan
    m = fold_metrics(np.load(d / "y_true.npy").astype(int), np.load(d / "y_prob.npy"), ("FALSE", "TRUE"))
    return get(m, "f1", "macro"), get(m, "auc", "positive")


def collect(t):
    rows = []
    for s in range(5):
        for k in range(10):
            r = {"task": t, "s": s, "k": k}
            for sch in ("base", "partial", "full"):
                r[f"{sch}_f1"], r[f"{sch}_auc"] = rgcn("runs/mimic_nested", t, sch, s, k)
                r[f"lc_{sch}_f1"], r[f"lc_{sch}_auc"] = rgcn("runs/mimic_nested_learnable_code", t, sch, s, k)
            r["q5_full_f1"], r["q5_full_auc"] = rgcn("runs/mimic_nested_q0.95", t, "full", s, k)
            for mdl in ("xgb", "rf", "lr"):
                r[f"{mdl}_f1"], r[f"{mdl}_auc"] = tab(t, s, k, mdl)
            r["base_collapsed"] = r["base_f1"] <= 0.34
            rows.append(r)
    return pd.DataFrame(rows)


def p(a, b):
    ok = a.notna() & b.notna()
    return ttest_rel(a[ok], b[ok]).pvalue if ok.sum() > 1 else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.concat([collect(t) for t in ARTICLE + list(SENS.values())])
    df.to_csv(OUT / "nested_results.csv", index=False)
    sub = df.groupby(["task", "s"]).mean(numeric_only=True).reset_index()
    cols = ["base_f1", "partial_f1", "full_f1", "lc_base_f1", "lc_partial_f1", "lc_full_f1", "xgb_f1", "rf_f1", "lr_f1",
            "full_auc", "xgb_auc"]
    head = ("| Task | Base | Partial | Full | lc Base | lc Partial | lc Full | XGB | RF | LR | Full AUC | XGB AUC "
            "| Base collapsed | Full−Base (p) | lc Full−Base (p) | Full−XGB (p) |")
    L = ["# Nested selection (top 10%): summary", "",
         "Macro-F1 (AUC where marked), mean over 5 subsamples x 10 folds. lc = learnable code-node vectors.", "",
         "## 1. Article tasks", "", head, "|---|" + "---|" * 15]

    def row(t):
        g = sub[sub.task == t]
        if g.empty:
            return f"| {t} | (missing) |"
        col = df[df.task == t].base_collapsed.mean()
        d = lambda a, b: f"{(g[a] - g[b]).mean():+.3f} ({p(g[a], g[b]):.2g})"
        return ("| " + t + " | " + " | ".join(f"{g[c].mean():.3f}" for c in cols) + f" | {col:.0%} | "
                + d("full_f1", "base_f1") + " | " + d("lc_full_f1", "lc_base_f1") + " | " + d("full_f1", "xgb_f1") + " |")
    L += [row(t) for t in ARTICLE]
    L += ["", "## 2. Sensitivity checks (Table S16)", "", head, "|---|" + "---|" * 15]
    for t, v in SENS.items():
        L += [row(t), row(v)]
    a = sub[sub.task == "post_hospital_discharge_mortality_30d"].set_index("s")
    b = sub[sub.task == SENS["post_hospital_discharge_mortality_30d"]].set_index("s")
    if len(a) and len(b):
        L += ["", "30-day mortality, same patients and folds (paired over 5 subsamples), without minus with the end-of-life codes: "
              + "; ".join(f"{m} {(b[m + '_f1'] - a[m + '_f1']).mean():+.3f} (p={ttest_rel(b[m + '_f1'], a[m + '_f1']).pvalue:.2g})"
                          for m in ("full", "xgb", "rf", "lr"))
              + f"; AUC Full {(b.full_auc - a.full_auc).mean():+.3f}, XGB {(b.xgb_auc - a.xgb_auc).mean():+.3f}."]
    L += ["", "## 3. Threshold confirmation (pre-specified: RGCN-Full macro-F1, top 5% minus top 10%, 40 pairs; "
          "adopt 5% if > 0 and p < 0.05)", ""]
    g = sub[sub.task.isin(CONF)].dropna(subset=["q5_full_f1", "full_f1"])
    if len(g) > 1:
        dd = g.q5_full_f1 - g.full_f1
        pf = ttest_rel(g.q5_full_f1, g.full_f1).pvalue
        L.append(f"- {len(g)} pairs, {dd.mean():+.4f} (p={pf:.3g}; 5% better in {(dd > 0).sum()}/{len(g)}); "
                 f"AUC {(g.q5_full_auc - g.full_auc).mean():+.4f} (p={ttest_rel(g.q5_full_auc, g.full_auc).pvalue:.3g}) → "
                 + ("top 5% adopted" if dd.mean() > 0 and pf < 0.05 else "top 10% remains primary"))
    (OUT / "nested_results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
