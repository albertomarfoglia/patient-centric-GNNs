"""Supplement section 'Learnable Code Embeddings' and Table S14: fixed random versus learnable code-node
vectors. Reads paper/output/nested_results.csv (paper/nested_summary.py) and writes
paper/output/tables/supp_learnable.tex."""
import sys
from pathlib import Path
import pandas as pd
from scipy.stats import ttest_rel
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tables import OUT, TAB, TASKS  # noqa: E402  (key, multi-line label, one-line label)

df = pd.read_csv(OUT / "nested_results.csv")
keys = [k for k, _, _ in TASKS]
d = df[df.task.isin(keys)]
assert len(d) == 550, len(d)
f = lambda x: f"{x.mean():.2f} $\\pm$ {x.std(ddof=1):.2f}"
rows = []
for k, lab, _ in TASKS:
    g = d[d.task == k]
    for i, (S, name) in enumerate([("base", "Base"), ("partial", "Partial"), ("full", "Full")]):
        first = rf"\multirow{{3}}{{*}}{{\begin{{tabular}}[c]{{@{{}}l@{{}}}}{lab}\end{{tabular}}}}" if i == 0 else ""
        rows.append(f"{first} & {name} & {f(g[S + '_f1'])} & {f(g[S + '_auc'])} & {f(g['lc_' + S + '_f1'])} & {f(g['lc_' + S + '_auc'])} \\\\"
                    + (r" \hline" if i == 2 else ""))
for i, (S, name) in enumerate([("base", "Base"), ("partial", "Partial"), ("full", "Full")]):
    first = r"\multirow{3}{*}{Mean (11 tasks)}" if i == 0 else ""
    m = lambda c: f"{d[c].mean():.3f}"
    rows.append(f"{first} & {name} & {m(S + '_f1')} & {m(S + '_auc')} & {m('lc_' + S + '_f1')} & {m('lc_' + S + '_auc')} \\\\" + (r" \hline" if i == 2 else ""))

col_fixed = (d.base_f1 <= 0.34).mean() * 100
col_lc = (d.lc_base_f1 <= 0.34).mean() * 100
s = d.groupby(["task", "s"])[["lc_full_f1", "lc_base_f1", "full_f1", "base_f1"]].mean()
p = ttest_rel(s.lc_full_f1, s.lc_base_f1).pvalue
t = d.groupby("task")[["lc_full_f1", "lc_base_f1"]].mean()
ntask = int((t.lc_full_f1 > t.lc_base_f1).sum())
print(f"collapsed Base: fixed {col_fixed:.0f}%, learnable {col_lc:.0f}%; lc Full-Base {(d.lc_full_f1 - d.lc_base_f1).mean():+.3f} p={p:.2g} tasks {ntask}/11")

tex = rf"""\section{{Learnable Code Embeddings}}\label{{sec:supp-learnable}}

In the main experiments every node starts from a fixed random vector (main-text Section~3.3), so in MEDS-RDF-Base the identity of an event's code reaches the patient node only through these untrained vectors, whereas in MEDS-RDF-Full it is also encoded by the relation type. To separate code identity from relation granularity, we repeated the schema comparison with one learnable vector for each \texttt{{meds:Code}} node, initialised from the same random draw and trained with the rest of the model; all other nodes keep their fixed random vectors. Graphs, SHAP-pruned event sets, nested cross-validation folds, hyperparameters and training procedure are identical to the main experiments (Table~\ref{{tab:supp-learnable}}).

With learnable code vectors, mean Macro-F1 of MEDS-RDF-Base rose from {d.base_f1.mean():.3f} to {d.lc_base_f1.mean():.3f}, while MEDS-RDF-Full changed little ({d.full_f1.mean():.3f} to {d.lc_full_f1.mean():.3f}). Full remained above Base by {(d.lc_full_f1 - d.lc_base_f1).mean():.3f} (paired $t$-test over the 55 task--subsample means, $p<0.001$) and was higher in {ntask} of 11 tasks. Part of the low score of Base with fixed vectors reflects training runs that predict a single class for all test patients (Macro-F1 $\leq 0.34$): {col_fixed:.0f}\% of the Base runs with fixed vectors, {col_lc:.0f}\% with learnable code vectors, and none for Full.

\begin{{table}}[ht]
\caption{{MEDS-RDF schema variants with fixed random versus learnable code-node vectors (RGCN2+Lit, top-10\% SHAP pruning within each fold). Macro-F1 and AUC, mean $\pm$ standard deviation over the 50 test folds (5 subsamples $\times$ 10 folds); the last block reports the means over the 11 tasks.}}
\label{{tab:supp-learnable}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccc}}
\hline
\multirow{{2}}{{*}}{{Task}} & \multirow{{2}}{{*}}{{Schema}} & \multicolumn{{2}}{{c}}{{Fixed random vectors}} & \multicolumn{{2}}{{c}}{{Learnable code vectors}} \\ \cline{{3-6}}
 &  & Macro-F1 & AUC & Macro-F1 & AUC \\ \hline
""" + "\n".join(rows) + r"""
\end{tabular}%
}
\end{table}
"""
TAB.mkdir(parents=True, exist_ok=True)
(TAB / "supp_learnable.tex").write_text(tex)
