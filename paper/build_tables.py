"""Result tables of the article and the Supplement, recomputed from the per-fold files.

Configuration: RGCN2+Lit as in the final grid (fixed random node vectors, literal_mode
scaled_no_time, text on, lr 5e-3, patience 50, B = 8, two layers); SHAP top-10% selection nested
in each training fold; tabular baselines on the same nested folds. Rows without selection
("Entire") and the computational cost (duration, CodeCarbon emissions, inference time) come from
the final grid (the nested runs record duration only).

Inputs:
  RGCN final grid  runs/mimic_final/<task>__<schema>__<pruning>__scaled_no_time__s<s>/
                   (python -m pcgnn run experiments/mimic_final.yaml)
  RGCN nested      runs/mimic_nested[...]/<task>__<schema>__nested__s<s>__fold<k>/ (python -m pcgnn.nested)
  tabular nested   data/mimic/exp-1k-nested/<task>/meds/<s>/fold<k>/{xgb,rf,lr}/
                   (prep/mimic/nested_selection.py, nested_baselines.py)
  tabular cost     data/mimic/exp-1k[-0.9]/<task>/meds/<s>/metrics_<n>/costs_per_fold[_ita].csv
                   (prep/mimic/tabular_models.py, fix_emissions_country.py)
  NEUROVASC        results/meds/RGCNNet/nv-<schema>-text-s<seed>/0 (experiments/neurovasc_seeded.py,
                   seeds 0-9; per fold, each metric is averaged over the seeds) and
                   data/neurovasc/exports/metrics_10000_rgcnfolds (prep/neurovasc/tabular_rgcn_folds.py)
Outputs: paper/output/tables/*.tex (one file per table) and paper/output/numbers.json
(every number quoted in the text).

    python paper/build_tables.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
MIMIC = Path(os.environ.get("MIMIC_DATA", ROOT / "data" / "mimic")).resolve()
NEUROVASC = Path(os.environ.get("NEUROVASC_DATA", ROOT / "data" / "neurovasc")).resolve()
OUT = ROOT / "paper" / "output"
TAB = OUT / "tables"
sys.path.insert(0, str(ROOT))
from pcgnn.metrics import fold_metrics  # noqa: E402

# key, multi-line label (Supplement layout), one-line label
TASKS = [
    ("first_24_in_hospital_mortality_v2", r"First 24h \\ in-hospital \\ mortality", "First 24h in-hospital mortality"),
    ("first_24_in_icu_mortality_v2", r"First 24h \\ in-ICU \\ mortality", "First 24h in-ICU mortality"),
    ("first_48_in_hospital_mortality_v2", r"First 48h \\ in-hospital \\ mortality", "First 48h in-hospital mortality"),
    ("first_48_in_icu_mortality_v2", r"First 48h \\ in-ICU \\ mortality", "First 48h in-ICU mortality"),
    ("first_48_in_icu_los_v2", r"LOS \\ in ICU \\ \textgreater 3 days", r"LOS in ICU \textgreater 3 days"),
    ("first_48_in_hospital_los_v2", r"LOS \\ in Hospital \\ \textgreater 3 days", r"LOS in Hospital \textgreater 3 days"),
    ("post_hospital_discharge_mortality_1y", r"1y \\ post-hospital- \\ discharge \\ mortality", "1y post-hospital-discharge mortality"),
    ("post_hospital_discharge_mortality_30d", r"30d \\ post-hospital- \\ discharge \\ mortality", "30d post-hospital-discharge mortality"),
    ("readmission_30d", r"30d \\ re-admission", "30d re-admission"),
    ("myocardial_infarction_1-5y_phenotyping", r"Myocardial \\ infarction \\ 1--5Y \\ phenotyping", r"Myocardial infarction 1--5Y phenotyping"),
    ("ckd_in_diabetics_within_5y_of_kidney_panel", r"CKD onset \\ in diabetics \\ 5Y from \\ kidney panel", "CKD onset in diabetics 5Y from kidney panel"),
]
LABEL = {k: (m, o) for k, m, o in TASKS}
# Supplement: one break pattern for every table (two lines, split at the same word)
SUPP2 = {
    "first_24_in_hospital_mortality_v2": r"First 24h in-hospital \\ mortality",
    "first_24_in_icu_mortality_v2": r"First 24h in-ICU \\ mortality",
    "first_48_in_hospital_mortality_v2": r"First 48h in-hospital \\ mortality",
    "first_48_in_icu_mortality_v2": r"First 48h in-ICU \\ mortality",
    "first_48_in_icu_los_v2": r"LOS in ICU \\ \textgreater{} 3 days",
    "first_48_in_hospital_los_v2": r"LOS in Hospital \\ \textgreater{} 3 days",
    "post_hospital_discharge_mortality_1y": r"1y post-hospital- \\ discharge mortality",
    "post_hospital_discharge_mortality_30d": r"30d post-hospital- \\ discharge mortality",
    "readmission_30d": r"30d re-admission",
    "myocardial_infarction_1-5y_phenotyping": r"Myocardial infarction \\ 1--5Y phenotyping",
    "ckd_in_diabetics_within_5y_of_kidney_panel": r"CKD onset in diabetics \\ 5Y from kidney panel",
}
N = {k: (886 if k.startswith("myocardial") else 1000) for k, _, _ in TASKS}
MAIN3 = ["first_24_in_icu_mortality_v2", "post_hospital_discharge_mortality_1y", "myocardial_infarction_1-5y_phenotyping"]
ABL = "first_24_in_hospital_mortality_v2"
COLS = {"f1_F": ("f1", "FALSE"), "f1_T": ("f1", "TRUE"), "f1_M": ("f1", "macro"), "f1_W": ("f1", "weighted"),
        "acc": ("accuracy", "all"), "auc": ("auc", "positive"), "auprc": ("auprc", "positive")}
S, K = range(5), range(10)


# ------------------------------------------------------------------ loaders (one row per fold)
def _wide(m: pd.DataFrame) -> dict:
    d = {(r.metric, r.scope): r.value for r in m.itertuples()}
    return {c: d[key] for c, key in COLS.items()}


def final(task, schema, pruning):
    rows = []
    for s in S:
        d = ROOT / f"runs/mimic_final/{task}__{schema}__{pruning}__scaled_no_time__s{s}"
        m, c = pd.read_csv(d / "metrics_per_fold.csv"), pd.read_csv(d / "costs_per_fold.csv").set_index("fold")
        meta = json.loads((d / "graph_meta.json").read_text())
        for k, g in m.groupby("fold"):
            rows.append({"s": s, "k": k, **_wide(g), "dur": c.loc[k, "duration_s"], "em": 1000 * c.loc[k, "emissions_kg"],
                         "inf_ms": 1000 * c.loc[k, "inference_s"], "inf_us_pp": 1000 * c.loc[k, "inference_ms_per_patient"],
                         "rel": meta["num_relations"], "edges": meta["num_edges"], "nodes": meta["num_entities"]})
    assert len(rows) == 50, (task, schema, pruning, len(rows))
    return pd.DataFrame(rows)


def nested(task, schema, root="runs/mimic_nested"):
    rows = []
    for s in S:
        for k in K:
            d = ROOT / root / f"{task}__{schema}__nested__s{s}__fold{k}"
            assert (d / "done").exists(), d
            meta = json.loads((d / "graph_meta.json").read_text())
            rows.append({"s": s, "k": k, **_wide(pd.read_csv(d / "metrics.csv")),
                         "dur": json.loads((d / "costs.json").read_text())["duration_s"],
                         "rel": meta["num_relations"], "edges": meta["num_edges"]})
    return pd.DataFrame(rows)


def tabular(task, model, sel="exp-1k-nested"):
    rows = []
    for s in S:
        for k in K:
            d = MIMIC / sel / task / "meds" / str(s) / f"fold{k}" / model
            m = fold_metrics(np.load(d / "y_true.npy").astype(int), np.load(d / "y_prob.npy"), ("FALSE", "TRUE"))
            rows.append({"s": s, "k": k, **_wide(m)})
    return pd.DataFrame(rows)


def xgb_cost(task, pruning):
    exp = "exp-1k-0.9" if pruning == "top10" else "exp-1k"
    rows = []
    for s in S:
        d = MIMIC / exp / task / "meds" / str(s) / f"metrics_{N[task]}"
        f = d / "costs_per_fold_ita.csv" if (d / "costs_per_fold_ita.csv").exists() else d / "costs_per_fold.csv"
        c = pd.read_csv(f)
        c = c[c.model == "xgboost"]
        assert len(c) == 10, f
        nfeat = len(__import__("joblib").load(d / "feature_names.joblib"))
        for r in c.itertuples():
            rows.append({"s": s, "k": r.fold, "dur": r.duration_s, "em": 1000 * r.emissions_kg,
                         "inf_ms": 1000 * r.inference_s, "n_test": r.n_test, "nfeat": nfeat})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ formatting
def ms(df, c, nd=2):
    return f"{df[c].mean():.{nd}f} $\\pm$ {df[c].std(ddof=1):.{nd}f}"


def cells(df, cols, bold=False, nd=2):
    out = [ms(df, c, nd) for c in cols]
    return [rf"\textbf{{{x}}}" for x in out] if bold else out


def comma(x, nd):
    return f"{x:.{nd}f}"  # decimal point (was a decimal comma)


NUM = {}


def save(name, text):
    TAB.mkdir(parents=True, exist_ok=True)
    if name.startswith("s_"):  # Supplement: thin spaces around the plus-minus sign
        text = text.replace(" $\\pm$ ", "\\,$\\pm$\\,")
    (TAB / f"{name}.tex").write_text(text)


# ================================================================== Table 3 (main): three tasks
def table_main():
    perf = ["f1_F", "f1_T", "f1_M", "acc", "auc", "auprc"]
    body = []
    for t in MAIN3:
        ent = {sch: final(t, sch, "entire") for sch in ("base", "partial")}
        top = {sch: nested(t, sch) for sch in ("base", "partial", "full")}
        cost = {sch: final(t, sch, "top10") for sch in ("base", "partial", "full")}
        xg, xgc = tabular(t, "xgb"), xgb_cost(t, "top10")
        be = max(ent, key=lambda s: ent[s].f1_M.mean())
        bt = max(top, key=lambda s: top[s].f1_M.mean())
        xbest = xg.f1_M.mean() >= top[bt].f1_M.mean()
        lab = LABEL[t][0]
        r = []
        r.append(rf"\multirow{{6}}{{*}}{{\begin{{tabular}}[c]{{@{{}}l@{{}}}}{lab}\end{{tabular}}}} & \multicolumn{{1}}{{c}}{{\multirow{{5}}{{*}}{{RGCN2+Lit}}}} & \multirow{{2}}{{*}}{{Entire}} & Base & "
                 + " & ".join(cells(ent["base"], perf, be == "base") + [ms(ent["base"], "dur", 1), ms(ent["base"], "em")]) + r" \\")
        r.append(r" & \multicolumn{1}{c}{} &  & Partial & " + " & ".join(cells(ent["partial"], perf, be == "partial")
                 + [ms(ent["partial"], "dur", 1), ms(ent["partial"], "em")]) + r" \\ \cline{3-12} ")
        first = True
        for sch in ("base", "partial", "full"):
            pre = (r" & \multicolumn{1}{c}{} & \multirow{3}{*}{\begin{tabular}[c]{@{}l@{}}Only \\ top 10\%\end{tabular}} & "
                   if first else r" & \multicolumn{1}{c}{} &  & ")
            first = False
            r.append(pre + sch.capitalize() + " & " + " & ".join(cells(top[sch], perf, bt == sch)
                     + [ms(cost[sch], "dur", 1), ms(cost[sch], "em")]) + r" \\")
        r.append(r" & XGBoost &  & Tabular & " + " & ".join(cells(xg, perf, xbest) + [ms(xgc, "dur"), ms(xgc, "em")]) + r" \\ \hline")
        body += r
        NUM[f"main_{t}"] = {"full_f1": top["full"].f1_M.mean(), "xgb_f1": xg.f1_M.mean()}
    head = r"""\begin{tabular}{llllcccccccc}
\hline
\multicolumn{1}{c}{\multirow{2}{*}{Task}} & \multirow{2}{*}{Model} & \multicolumn{1}{c}{\multirow{2}{*}{Dataset}} & \multicolumn{1}{c}{\multirow{2}{*}{Schema}} & \multicolumn{3}{c}{F1-score} & \multirow{2}{*}{Accuracy} & \multirow{2}{*}{AUC} & \multirow{2}{*}{AUPRC} & \multirow{2}{*}{\begin{tabular}[c]{@{}c@{}}Duration\\ (s)\end{tabular}} & \multirow{2}{*}{\begin{tabular}[c]{@{}c@{}}Emission\\ (gCO2eq)\end{tabular}} \\ \cline{5-7}
\multicolumn{1}{c}{} &  & \multicolumn{1}{c}{} & \multicolumn{1}{c}{} & False & True & Macro &  &  &  &  &  \\ \hline
"""
    save("t3_main", head + "\n".join(body) + "\n\\end{tabular}%\n")


# ================================================================== ablation (main): first 24h in-hospital mortality
def table_ablation():
    perf = ["f1_F", "f1_T", "f1_M", "f1_W", "acc", "auc", "auprc"]
    ent = {sch: final(ABL, sch, "entire") for sch in ("base", "partial")}
    rows = {
        "e_base": ent["base"], "e_partial": ent["partial"],
        "q30": nested(ABL, "full", "runs/mimic_nested_q0.7"), "q15": nested(ABL, "full", "runs/mimic_nested_q0.85"),
        "base": nested(ABL, "base"), "partial": nested(ABL, "partial"), "full": nested(ABL, "full"),
        "reltime": nested(ABL, "full", "runs/mimic_nested_variants/reltime"),
        "notext": nested(ABL, "full", "runs/mimic_nested_variants/no_text"),
        "q5": nested(ABL, "full", "runs/mimic_nested_q0.95"), "q1": nested(ABL, "full", "runs/mimic_nested_q0.99"),
    }
    best = max(["q30", "q15", "base", "partial", "full", "reltime", "notext", "q5", "q1"], key=lambda r: rows[r].f1_M.mean())
    size = lambda r: [f"{rows[r].rel.mean():.0f}", f"{rows[r].edges.mean():,.0f}"]
    line = lambda r: " & ".join(size(r) + cells(rows[r], perf, r == best))
    b = [
        r"\multirow{2}{*}{Entire} & Base & " + line("e_base") + r" \\",
        r" & Partial & " + line("e_partial") + r" \\ \hline",
        r"Only top 30\% & \multirow{2}{*}{Full} & " + line("q30") + r" \\",
        r"Only top 15\% &  & " + line("q15") + r" \\ \hline",
        r"\multirow{5}{*}{Only top 10\%} & Base & " + line("base") + r" \\",
        r" & Partial & " + line("partial") + r" \\",
        r" & Full & " + line("full") + r" \\",
        r" & Full (relative time) & " + line("reltime") + r" \\",
        r" & Full (no text) & " + line("notext") + r" \\ \hline",
        r"Only top 5\% & \multirow{2}{*}{Full} & " + line("q5") + r" \\",
        r"Only top 1\% &  & " + line("q1") + r" \\ \hline",
        r"\multicolumn{11}{c}{\textbf{Task : First 24h in-hospital mortality}} \\ \hline",
    ]
    head = r"""\begin{tabular}{llccccccccc}
\hline
\multicolumn{1}{c}{\multirow{2}{*}{Dataset}} & \multicolumn{1}{c}{\multirow{2}{*}{\begin{tabular}[c]{@{}c@{}}MEDS-RDF variant\end{tabular}}} & \multicolumn{1}{c}{\multirow{2}{*}{\begin{tabular}[c]{@{}c@{}}Relation\\ types\end{tabular}}} & \multicolumn{1}{c}{\multirow{2}{*}{Edges}} & \multicolumn{4}{c}{F1-score} & \multirow{2}{*}{Accuracy} & \multirow{2}{*}{AUC} & \multirow{2}{*}{AUPRC} \\ \cline{5-8}
\multicolumn{1}{c}{} & \multicolumn{1}{c}{} & \multicolumn{1}{c}{} & \multicolumn{1}{c}{} & False & True & Macro & Weighted &  &  &  \\ \hline
"""
    save("t_ablation", head + "\n".join(b) + "\n\\end{tabular}%\n")
    NUM["ablation"] = {r: {"f1": rows[r].f1_M.mean(), "auc": rows[r].auc.mean(), "rel": rows[r].rel.mean(),
                           "edges": rows[r].edges.mean()} for r in rows}
    full = rows["full"]
    for r in ("reltime", "notext", "q30", "q15", "q5", "q1"):
        NUM["ablation"][r]["p_f1_vs_full"] = float(ttest_rel(rows[r].f1_M, full.f1_M).pvalue)
        NUM["ablation"][r]["p_auc_vs_full"] = float(ttest_rel(rows[r].auc, full.auc).pvalue)


# ================================================================== S7: schema progression, 11 tasks
def table_schema_full():
    perf = ["f1_F", "f1_T", "f1_M", "acc", "auc", "auprc"]
    body, order = [], 0
    summ = {}
    for t, _, _ in TASKS:
        lab = SUPP2[t]
        ent = {sch: final(t, sch, "entire") for sch in ("base", "partial")}
        top = {sch: nested(t, sch) for sch in ("base", "partial", "full")}
        allr = {("entire", s): ent[s] for s in ent} | {("top10", s): top[s] for s in top}
        win = max(allr, key=lambda x: allr[x].f1_M.mean())
        o = top["base"].f1_M.mean() < top["partial"].f1_M.mean() < top["full"].f1_M.mean()
        order += o
        summ[t] = {f"{d}_{s}": allr[(d, s)].f1_M.mean() for d, s in allr}
        r = [rf"\multirow{{5}}{{*}}{{\begin{{tabular}}[c]{{@{{}}l@{{}}}}{lab}\end{{tabular}}}} & \multirow{{2}}{{*}}{{Entire}} & Base & "
             + " & ".join(cells(ent["base"], perf, win == ("entire", "base"))) + r" \\",
             r" &  & Partial & " + " & ".join(cells(ent["partial"], perf, win == ("entire", "partial"))) + r" \\ \cline{2-9} "]
        for i, sch in enumerate(("base", "partial", "full")):
            pre = (r" & \multirow{3}{*}{\begin{tabular}[c]{@{}l@{}}Only \\ top 10\%\end{tabular}} & " if i == 0 else r" &  & ")
            end = r" \\ \hline" if sch == "full" else r" \\"
            r.append(pre + sch.capitalize() + " & " + " & ".join(cells(top[sch], perf, win == ("top10", sch))) + end)
        body += r
    NUM["schema"] = {"order_count": int(order), "per_task": summ,
                     "winner_full_top10": sum(max(v, key=v.get) == "top10_full" for v in summ.values())}
    head = r"""\begin{tabular}{lllcccccc}
\hline
\multicolumn{1}{c}{\multirow{4}{*}{Task}} & \multicolumn{1}{c}{\multirow{4}{*}{Dataset}} & \multicolumn{1}{c}{\multirow{4}{*}{\begin{tabular}[c]{@{}c@{}}Schema\end{tabular}}} & \multicolumn{3}{c}{\multirow{2}{*}{F1-score}} & \multirow{4}{*}{Accuracy} & \multirow{4}{*}{AUC} & \multirow{4}{*}{AUPRC} \\
\multicolumn{1}{c}{} & \multicolumn{1}{c}{} & \multicolumn{1}{c}{} & \multicolumn{3}{c}{} &  &  &  \\ \cline{4-6}
\multicolumn{1}{c}{} & \multicolumn{1}{c}{} & \multicolumn{1}{c}{} & \multirow{2}{*}{False} & \multirow{2}{*}{True} & \multirow{2}{*}{Macro} &  &  &  \\
\multicolumn{1}{c}{} & \multicolumn{1}{c}{} & \multicolumn{1}{c}{} &  &  &  &  &  &  \\ \hline
"""
    save("s_schema_full", head + "\n".join(body) + "\n\\end{tabular}%\n")


# ================================================================== S8 depth and bases (first 24h, nested)
def table_depth_bases():
    perf = ["f1_F", "f1_T", "f1_M", "acc", "auc", "auprc"]
    head = r"""\begin{tabular}{cccccccc}
\hline
\multirow{4}{*}{%s} & \multicolumn{3}{c}{\multirow{2}{*}{F1-score}} & \multirow{4}{*}{Accuracy} & \multirow{4}{*}{AUC} & \multirow{4}{*}{AUPRC} & \multirow{4}{*}{Duration (s)} \\
& \multicolumn{3}{c}{} &  &  &  &  \\ \cline{2-4}
& \multirow{2}{*}{False} & \multirow{2}{*}{True} & \multirow{2}{*}{Macro} &  &  &  &  \\
&  &  &  &  &  &  &  \\ \hline
"""
    foot = "\\hline\n\\multicolumn{8}{c}{\\textbf{Task : First 24h in-hospital mortality}} \\\\ \\hline\n\\end{tabular}%\n"
    ref = nested(ABL, "full")
    dep = {2: ref} | {L: nested(ABL, "full", f"runs/mimic_nested_variants/layers{L}") for L in (3, 4, 5)}
    b = [f"RGCN{L}+Lit & " + " & ".join(cells(d, perf) + [ms(d, "dur", 1)]) + r" \\" for L, d in dep.items()]
    save("s_depth", head % "Depth" + "\n".join(b) + "\n" + foot)
    NUM["depth"] = {L: {"f1": d.f1_M.mean(), "auc": d.auc.mean(), "dur": d.dur.mean(),
                        "p_f1_vs_2": None if L == 2 else float(ttest_rel(d.f1_M, ref.f1_M).pvalue)} for L, d in dep.items()}
    b, NUM["bases"] = [], {}
    for sch in ("base", "partial", "full"):
        r8 = nested(ABL, sch)
        for B in (4, 8, 16):
            d = r8 if B == 8 else nested(ABL, sch, f"runs/mimic_nested_variants/bases{B}")
            b.append(f"{sch.capitalize()}, $B={B}$ & " + " & ".join(cells(d, perf) + [ms(d, "dur", 1)]) + r" \\")
            NUM["bases"][f"{sch}_{B}"] = {"f1": d.f1_M.mean(), "auc": d.auc.mean(),
                                          "p_f1_vs_8": None if B == 8 else float(ttest_rel(d.f1_M, r8.f1_M).pvalue),
                                          "p_auc_vs_8": None if B == 8 else float(ttest_rel(d.auc, r8.auc).pvalue)}
    save("s_bases", head % r"Variant, $B$" + "\n".join(b) + "\n" + foot)


# ================================================================== S9 tabular vs RGCN, S10 paired tests
def table_tabular():
    perf = ["f1_F", "f1_T", "f1_M", "acc", "auc", "auprc"]
    body, means = [], {m: [] for m in ("lr", "rf", "xgb", "rgcn")}
    st, n_xgb_higher, n_sig = [], 0, 0
    for t, _, one in TASKS:
        lab = SUPP2[t]
        d = {"lr": tabular(t, "lr"), "rf": tabular(t, "rf"), "xgb": tabular(t, "xgb"), "rgcn": nested(t, "full")}
        for m in d:
            means[m].append(d[m].f1_M.mean())
        best = max(d, key=lambda m: d[m].f1_M.mean())
        names = {"lr": "LR", "rf": "RF", "xgb": "XGBoost", "rgcn": "RGCN2+Lit"}
        for i, m in enumerate(("lr", "rf", "xgb", "rgcn")):
            pre = rf"\multirow{{4}}{{*}}{{\begin{{tabular}}[c]{{@{{}}l@{{}}}}{lab}\end{{tabular}}}} & " if i == 0 else " & "
            end = r" \\ \hline" if m == "rgcn" else r" \\"
            body.append(pre + names[m] + " & " + " & ".join(cells(d[m], perf, m == best)) + end)
        # S10: subsample level (mean of the 10 fold scores)
        g = d["rgcn"].groupby("s").f1_M.mean().values, d["xgb"].groupby("s").f1_M.mean().values
        delta, p = (g[0] - g[1]).mean(), ttest_rel(g[0], g[1]).pvalue
        n_xgb_higher += delta < 0
        n_sig += p < 0.05
        for i in range(5):
            if i == 0:
                st.append(rf"\multirow{{5}}{{*}}{{\begin{{tabular}}[c]{{@{{}}l@{{}}}}{SUPP2[t]}\end{{tabular}}}} & 1 & {comma(g[0][0], 3)} & {comma(g[1][0], 3)} & "
                          rf"\multirow{{5}}{{*}}{{{comma(delta, 4)}}} & \multirow{{5}}{{*}}{{{comma(p, 4) if p >= 1e-4 else '$<$0.0001'}}} & \multirow{{5}}{{*}}{{{p < 0.05}}} \\")
            else:
                st.append(rf" & {i + 1} & {comma(g[0][i], 3)} & {comma(g[1][i], 3)} &  &  &  \\" + (r" \hline" if i == 4 else ""))
        NUM.setdefault("s10", {})[t] = {"delta": delta, "p": p}
    head = r"""\begin{tabular}{llcccccc}
\hline
\multicolumn{1}{c}{\multirow{4}{*}{Task}} & \multicolumn{1}{c}{\multirow{4}{*}{Model}} & \multicolumn{3}{c}{\multirow{2}{*}{F1-score}} & \multirow{4}{*}{Accuracy} & \multirow{4}{*}{AUC} & \multirow{4}{*}{AUPRC} \\
\multicolumn{1}{c}{} & \multicolumn{1}{c}{} & \multicolumn{3}{c}{} &  &  &  \\ \cline{3-5}
\multicolumn{1}{c}{} & \multicolumn{1}{c}{} & \multirow{2}{*}{False} & \multirow{2}{*}{True} & \multirow{2}{*}{Macro} &  &  &  \\
\multicolumn{1}{c}{} & \multicolumn{1}{c}{} &  &  &  &  &  &  \\ \hline
"""
    save("s_tabular_full", head + "\n".join(body) + "\n\\end{tabular}%\n")
    head10 = r"""\begin{tabular}{lcccccc}
\hline
\multicolumn{1}{c}{\multirow{4}{*}{Task}} & \multicolumn{1}{c}{\multirow{4}{*}{Subsample}} & \multirow{4}{*}{\begin{tabular}[c]{@{}c@{}}Macro-F1\\ RGCN2+Lit\end{tabular}} & \multirow{4}{*}{\begin{tabular}[c]{@{}c@{}}Macro-F1\\ XGBoost\end{tabular}} & \multirow{4}{*}{$\Delta$ Macro-F1} & \multirow{4}{*}{$p$-value} & \multirow{4}{*}{\begin{tabular}[c]{@{}c@{}}Significant\\ ($p<0.05$)\end{tabular}} \\
\multicolumn{1}{c}{} & \multicolumn{1}{c}{} &  &  &  &  &  \\
\multicolumn{1}{c}{} & \multicolumn{1}{c}{} &  &  &  &  &  \\
\multicolumn{1}{c}{} & \multicolumn{1}{c}{} &  &  &  &  &  \\ \hline
"""
    save("s_xgb_statistical", head10 + "\n".join(st) + "\n\\end{tabular}%\n")
    NUM["tabular_means"] = {m: float(np.mean(v)) for m, v in means.items()}
    NUM["xgb_vs_rgcn"] = {"xgb_higher": int(n_xgb_higher), "significant": int(n_sig)}
    NUM["best_tabular_count"] = None


# ================================================================== S12-S13 sustainability, S14 inference
SUST_A = ["first_24_in_hospital_mortality_v2", "first_24_in_icu_mortality_v2", "first_48_in_hospital_mortality_v2",
          "first_48_in_icu_mortality_v2", "first_48_in_icu_los_v2"]
SUST_B = ["post_hospital_discharge_mortality_1y", "first_48_in_hospital_los_v2", "post_hospital_discharge_mortality_30d",
          "readmission_30d", "myocardial_infarction_1-5y_phenotyping", "ckd_in_diabetics_within_5y_of_kidney_panel"]


def table_sustainability():
    head = r"""\begin{tabular}{llllcc}
\hline
\multicolumn{1}{c}{Task} & \multicolumn{1}{c}{Dataset} & Model & \multicolumn{1}{c}{Schema} & Duration (s) & {\begin{tabular}[c]{@{}l@{}}Emission \\ (gCO2eq) \end{tabular}} \\ \hline
"""
    for name, tasks in (("s_sust_a", SUST_A), ("s_sust_b", SUST_B)):
        body = []
        for t in tasks:
            rg = {("entire", s): final(t, s, "entire") for s in ("base", "partial")} | \
                 {("top10", s): final(t, s, "top10") for s in ("base", "partial", "full")}
            xg = {"entire": xgb_cost(t, "entire"), "top10": xgb_cost(t, "top10")}
            mx = max(rg, key=lambda x: rg[x].dur.mean())
            c = lambda df, b: [rf"\textbf{{{v}}}" if b else v for v in (ms(df, "dur", 1), ms(df, "em"))]
            lab = SUPP2[t]
            body += [rf"\multirow{{7}}{{*}}{{\begin{{tabular}}[c]{{@{{}}l@{{}}}}{lab}\end{{tabular}}}} & \multirow{{3}}{{*}}{{Entire}} & \multirow{{2}}{{*}}{{RGCN2+Lit}} & MEDS-RDF-Base & "
                     + " & ".join(c(rg[("entire", "base")], mx == ("entire", "base"))) + r" \\",
                     r" &  &  & MEDS-RDF-Partial & " + " & ".join(c(rg[("entire", "partial")], mx == ("entire", "partial"))) + r" \\",
                     r" &  & XGBoost & Tabular & " + " & ".join([ms(xg["entire"], "dur"), ms(xg["entire"], "em")]) + r" \\ \cline{2-6} ",
                     r" & \multirow{4}{*}{\begin{tabular}[c]{@{}l@{}}Only\\ top 10\%\end{tabular}} & \multirow{3}{*}{RGCN2+Lit} & MEDS-RDF-Base & "
                     + " & ".join(c(rg[("top10", "base")], mx == ("top10", "base"))) + r" \\",
                     r" &  &  & MEDS-RDF-Partial & " + " & ".join(c(rg[("top10", "partial")], mx == ("top10", "partial"))) + r" \\",
                     r" &  &  & MEDS-RDF-Full & " + " & ".join(c(rg[("top10", "full")], mx == ("top10", "full"))) + r" \\",
                     r" &  & XGBoost & Tabular & " + " & ".join([ms(xg["top10"], "dur"), ms(xg["top10"], "em")]) + r" \\ \hline"]
        save(name, head + "\n".join(body) + "\n\\end{tabular}%\n")


def table_inference():
    body = []
    for t in MAIN3:
        r = [rf"\multirow{{4}}{{*}}{{\begin{{tabular}}[c]{{@{{}}l@{{}}}}{SUPP2[t]}\end{{tabular}}}} "]
        for i, sch in enumerate(("base", "partial", "full")):
            d = final(t, sch, "top10")
            d0 = d[d.s == 0]
            line = (f"& \\begin{{tabular}}[c]{{@{{}}l@{{}}}}RGCN2+Lit,\\\\ MEDS-RDF-{sch.capitalize()}\\end{{tabular}} & {int(d0.nodes.iloc[0]):,} & {int(d0.edges.iloc[0]):,} & "
                    f"{int(d0.rel.iloc[0])} & {d0.inf_ms.mean():.1f} $\\pm$ {d0.inf_ms.std(ddof=1):.1f} & {d0.inf_us_pp.mean():.0f} \\\\")
            r.append(line if i == 0 else "\t\t" + line)
        x = xgb_cost(t, "top10")
        x0 = x[x.s == 0]
        r.append(f"\t\t& XGBoost & \\multicolumn{{3}}{{c}}{{{int(x0.nfeat.iloc[0])} features}} & {x0.inf_ms.mean():.1f} $\\pm$ "
                 f"{x0.inf_ms.std(ddof=1):.1f} & {1000 * (x0.inf_ms / x0.n_test).mean():.0f} \\\\ \\hline")
        body.append("\n".join(r))
    head = r"""\begin{tabular}{llrrrrr}
\hline
Task & Model & Nodes & Edges & \begin{tabular}[c]{@{}c@{}}Relation\\ types\end{tabular} & \begin{tabular}[c]{@{}c@{}}Inference\\ (ms)\end{tabular} & \begin{tabular}[c]{@{}c@{}}Per patient\\ ($\mu$s)\end{tabular} \\ \hline
"""
    save("s_inference", head + "\n".join(body) + "\n\\end{tabular}%\n")


# ================================================================== NEUROVASC (RGCN: 10 seeds per schema)
def _neurovasc_fold_rows(d):
    """Per-fold metrics of one run: F1 per class, Macro-F1, accuracy, macro AUC, macro AP."""
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
    from sklearn.preprocessing import label_binarize
    rows = []
    for k in K:
        yt = np.load(d / str(k) / "y_true.npy").astype(int)
        yp = np.load(d / str(k) / "y_prob.npy")
        yt = yt.argmax(1) if yt.ndim > 1 else yt
        pr = yp.argmax(1)
        f = f1_score(yt, pr, average=None, labels=[0, 1, 2])
        rows.append([f[0], f[1], f[2], f.mean(), accuracy_score(yt, pr),
                     roc_auc_score(yt, yp, multi_class="ovr", average="macro"),
                     average_precision_score(label_binarize(yt, classes=[0, 1, 2]), yp, average="macro")])
    return np.array(rows)


def table_neurovasc():
    tabroot = NEUROVASC / "exports" / "metrics_10000_rgcnfolds"
    models = [(f"RGCN2+Lit, MEDS-RDF-{s.capitalize()}", [ROOT / f"results/meds/RGCNNet/nv-{s}-text-s{i}/0" for i in range(10)])
              for s in ("base", "partial", "full")] + \
             [("Logistic Regression", [tabroot / "lr"]), ("Random Forest", [tabroot / "rf"]), ("XGBoost", [tabroot / "xgboost"])]
    res, death0 = {}, {}
    for name, dirs in models:
        runs = np.array([_neurovasc_fold_rows(d) for d in dirs])   # runs x folds x 7
        res[name] = runs.mean(0)                                     # per fold, averaged over the seeds
        death0[name] = f"{int((runs[:, :, 2] == 0).sum())}/{runs.shape[0] * runs.shape[1]}"
    fm = lambda a: " & ".join(f"{a[:, i].mean():.3f} $\\pm$ {a[:, i].std(ddof=1):.3f}" for i in range(7))
    two = lambda n: ("RGCN2+Lit, " + n.split("MEDS-RDF-")[1]) if n.startswith("RGCN2+Lit") else n
    lines = [f"\t\t{two(n)} & {fm(a)} \\\\" for n, a in res.items()]
    lines.insert(3, "\t\t\\hline")
    head = ("\t\\begin{tabular}{lccccccc}\n\t\t\\hline\n\t\t\\textbf{Model} & \\textbf{F1 Home} & \\textbf{F1 Rehab.} & "
            "\\textbf{F1 Death} & \\textbf{Macro-F1} & \\textbf{Accuracy} & \\textbf{AUC} & \\textbf{AP} \\\\\n\t\t\\hline\n")
    save("s_neurovasc", head + "\n".join(lines) + "\n\t\t\\hline\n\t\\end{tabular}%\n")
    full, part, base = res["RGCN2+Lit, MEDS-RDF-Full"], res["RGCN2+Lit, MEDS-RDF-Partial"], res["RGCN2+Lit, MEDS-RDF-Base"]
    w = lambda a, b, i: float(ttest_rel(a[:, i], b[:, i]).pvalue)
    NUM["neurovasc"] = {
        "means": {n: {"f1": a[:, 3].mean(), "auc": a[:, 5].mean()} for n, a in res.items()},
        "death_f1_zero_runs": death0,
        "p": {f"full_vs_{o}": {"auc": w(full, res[n], 5), "f1": w(full, res[n], 3),
                               "wins_f1": int((full[:, 3] > res[n][:, 3]).sum())}
              for o, n in (("base", "RGCN2+Lit, MEDS-RDF-Base"), ("partial", "RGCN2+Lit, MEDS-RDF-Partial"),
                           ("xgb", "XGBoost"), ("rf", "Random Forest"), ("lr", "Logistic Regression"))},
        "partial_vs_base": {"auc": w(part, base, 5), "f1": w(part, base, 3)},
    }


def main():
    for f in (table_main, table_ablation, table_schema_full, table_depth_bases, table_tabular,
              table_sustainability, table_inference, table_neurovasc):
        f()
        print("built", f.__name__, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))


if __name__ == "__main__":
    main()
