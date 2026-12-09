"""Supplement section 'Threshold Confirmation' and Table S13: top 5% versus top 10% SHAP threshold for
RGCN2+Lit with MEDS-RDF-Full (nested selection). Reads paper/output/nested_results.csv
(paper/nested_summary.py) and writes paper/output/tables/supp_threshold.tex."""
import sys
from pathlib import Path
import pandas as pd
from scipy.stats import ttest_rel
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tables import OUT, TAB, TASKS  # noqa: E402  (key, multi-line label, one-line label)
ONE = {k: o for k, _, o in TASKS}
DEV = ["first_24_in_hospital_mortality_v2", "readmission_30d", "ckd_in_diabetics_within_5y_of_kidney_panel"]
CONF = [k for k, _, _ in TASKS if k not in DEV]
assert len(CONF) == 8
d = pd.read_csv(OUT / "nested_results.csv")
d = d[d.task.isin(DEV + CONF)].dropna(subset=["q5_full_f1"])
assert len(d) == 550
g = d.groupby(["task", "s"])[["q5_full_f1", "full_f1", "q5_full_auc", "full_auc"]].mean().reset_index()

def block(tasks, name):
    rows = []
    for t in tasks:
        x = g[g.task == t]
        rows.append(f"{ONE[t]} & {x.q5_full_f1.mean():.3f} & {x.full_f1.mean():.3f} & {x.q5_full_auc.mean():.3f} & {x.full_auc.mean():.3f} \\\\")
    x = g[g.task.isin(tasks)]
    pf, pa = ttest_rel(x.q5_full_f1, x.full_f1).pvalue, ttest_rel(x.q5_full_auc, x.full_auc).pvalue
    fmt = lambda p: f"$p={p:.2f}$" if p >= 0.01 else f"$p={p:.3f}$"
    rows.append(rf"\textit{{Pooled ({len(x)} pairs)}} & \multicolumn{{2}}{{c}}{{{(x.q5_full_f1 - x.full_f1).mean():+.3f} ({fmt(pf)})}} & \multicolumn{{2}}{{c}}{{{(x.q5_full_auc - x.full_auc).mean():+.3f} ({fmt(pa)})}} \\ \hline")
    return [rf"\multicolumn{{5}}{{l}}{{\textbf{{{name}}}}} \\"] + rows, (x.q5_full_f1 - x.full_f1).mean(), pf, (x.q5_full_auc - x.full_auc).mean(), pa

dev, ddf, dpf, dda, dpa = block(DEV, "Development tasks")
conf, cdf, cpf, cda, cpa = block(CONF, "Confirmation tasks (pre-specified)")
print(f"dev F1 {ddf:+.4f} p={dpf:.3g} AUC {dda:+.4f} p={dpa:.3g}; conf F1 {cdf:+.4f} p={cpf:.3g} AUC {cda:+.4f} p={cpa:.3g}")

tex = rf"""\section{{Threshold Confirmation}}\label{{sec:supp-threshold}}

The SHAP retention threshold was examined on three development tasks (\emph{{First 24h in-hospital mortality}}, \emph{{30d re-admission}}, and \emph{{CKD onset in diabetics 5Y from kidney panel}}) at the top 5\%, 10\%, and 15\%, with selection nested within each fold. On these tasks, the top 5\% gave a higher Macro-F1 than the top 10\% for RGCN2+Lit with MEDS-RDF-Full (Table~\ref{{tab:supp-threshold}}). Because this comparison used the same test folds that would then be reported, adopting the top 5\% on its basis would bias the results. We therefore fixed a decision rule before running the remaining eight tasks: the top 5\% would replace the top 10\% only if the mean Macro-F1 difference (top 5\% minus top 10\%), paired over the 40 task--subsample pairs and tested with a two-sided paired $t$-test, was positive with $p<0.05$. The difference was {cdf:+.3f} ($p={cpf:.2f}$), so the top 10\% was kept for all tasks. AUC, a secondary outcome not used for the decision, differed by {cda:+.3f} ($p={cpa:.2f}$).

\begin{{table}}[ht]
\caption{{Top 5\% versus top 10\% SHAP retention threshold for RGCN2+Lit with MEDS-RDF-Full (nested selection): mean Macro-F1 and AUC over the 50 test folds per task. Pooled: mean difference (top 5\% minus top 10\%) over task--subsample pairs, with a two-sided paired $t$-test.}}
\label{{tab:supp-threshold}}
\centering
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccc}}
\hline
\multirow{{2}}{{*}}{{Task}} & \multicolumn{{2}}{{c}}{{Macro-F1}} & \multicolumn{{2}}{{c}}{{AUC}} \\ \cline{{2-5}}
 & Top 5\% & Top 10\% & Top 5\% & Top 10\% \\ \hline
""" + "\n".join(dev + conf) + r"""
\end{tabular}%
}
\end{table}
"""
TAB.mkdir(parents=True, exist_ok=True)
(TAB / "supp_threshold.tex").write_text(tex)
