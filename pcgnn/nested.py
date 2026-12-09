"""RGCN2+Lit with SHAP selection nested in each training fold (one model per fold).

For each (task, subsample s, fold k), the graph built from the codes selected on train(k)+val(k)
(prep/mimic: nested_selection.py, convert_nested.py) is preprocessed with the settings of the final
grid (experiments/mimic_final.yaml: top10 row, literal_mode scaled_no_time); the model is trained on
train(k) with early stopping on val(k) and evaluated on test(k), with the seeds pcgnn.runner uses
for fold k. Patients without any selected event have no subject node: they are left out of
training and validation and get the training prevalence of fold k (as XGBoost, RF and LR).

Output: runs/mimic_nested[_<embeddings>][_q<q>]/<task>__<schema>__nested__s<s>__fold<k>/
        {metrics.csv, predictions.csv, costs.json, graph_meta.json, provenance.json, done}
        (--variant: runs/mimic_nested_variants/<variant>[_<embeddings>][_q<q>]/...)

    CUDA_VISIBLE_DEVICES=0 python -m pcgnn.nested --task readmission_30d [--schema full]
        [--embeddings learnable_code] [--quantile 0.95] [--variant layers3]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Specs that provide the settings, data directory and fold files of each task.
SPECS = [ROOT / "experiments/mimic_final.yaml", ROOT / "experiments/mimic_sensitivity.yaml"]


def base_run(task: str, schema: str, s: int):
    """The final-grid run of (task, schema, top10, subsample s), from the spec that lists the task."""
    from pcgnn.config import ExperimentSpec
    for spec in SPECS:
        runs = [r for r in ExperimentSpec.load(spec).expand()
                if r.task == task and r.schema == schema and r.pruning == "top10" and r.subsample == s]
        if runs:
            return runs[0]
    raise SystemExit(f"task {task} (schema {schema}, subsample {s}) is in none of {[p.name for p in SPECS]}")


def load_graph_partial(run, cache: Path):
    """pcgnn.graph.load_graph, but subjects absent from the graph are allowed (returned separately)."""
    import joblib
    import torch
    from torch_geometric.data import Data
    from pcgnn.graph import _read_entities
    from pcgnn.preprocess import CODE_IRI_PREFIX
    iris = _read_entities(cache / "entities.tsv")
    index = {iri: i for i, iri in enumerate(iris)}
    node = np.array([index.get(f"{run.subject_iri_prefix}{i}", -1) for i in range(run.num_patients)])
    y = np.asarray(joblib.load(run.labels_path)).astype(int)
    assert len(y) == run.num_patients
    triples = torch.from_numpy(np.load(cache / "triples.npy"))
    data = Data(edge_index=torch.stack([triples[:, 2], triples[:, 0]]), edge_type=triples[:, 1], num_nodes=len(iris))
    data.num_relations = int(data.edge_type.max()) + 1

    def channel(name):
        x = torch.from_numpy(np.load(cache / f"{name}.npy")).float().view(-1, 1)
        return torch.nan_to_num(x, nan=0.0), (~torch.isnan(x)).float()
    data.value_x, data.value_mask = channel("value")
    data.time_x, data.time_mask = channel("time")
    if run.features.include_text:
        data.txt_x = torch.from_numpy(np.load(cache / "text.npy")).float()
        data.txt_mask = (data.txt_x.abs().sum(dim=1) != 0).float()
    if (cache / "patient.npy").exists():      # literal_mode "scaled_no_time_patient" (as pcgnn.graph.load_graph)
        data.patient_x = torch.from_numpy(np.load(cache / "patient.npy")).float()
        data.patient_mask = torch.zeros(len(iris))
        data.patient_mask[torch.as_tensor(node[node >= 0])] = 1.0
    data.is_code = torch.tensor([iri.startswith(CODE_IRI_PREFIX) for iri in iris])
    data.is_patient = torch.zeros(len(iris), dtype=torch.bool)
    data.is_patient[torch.as_tensor(node[node >= 0])] = True
    return data, node, y, json.loads((cache / "meta.json").read_text())


# One setting changed with respect to the main configuration. no_text, reltime, layers* and bases*
# are the sensitivity analyses of the article. patient (patient-level features on the subject node)
# and gcn (relation-agnostic GCNConv instead of RGCNConv, longer training; the learning rate must be
# given with --lr) are additional controls that are not reported in the article.
_PATIENT = ("features", {"literal_mode": "scaled_no_time_patient"})
_GCN = [("model", {"name": "gcn_lit"}), ("train", {"patience": 300, "max_epochs": 5000})]
VARIANTS = {
    "no_text": [("features", {"include_text": False})],
    "reltime": [("features", {"literal_mode": "scaled_relative"})],
    "layers3": [("model", {"num_layers": 3})],
    "layers4": [("model", {"num_layers": 4})],
    "layers5": [("model", {"num_layers": 5})],
    "bases4": [("model", {"num_bases": 4})],
    "bases16": [("model", {"num_bases": 16})],
    "patient": [_PATIENT],
    "gcn": _GCN,
    "gcn_patient": _GCN + [_PATIENT],
}


def run_fold(task: str, s: int, k: int, out_root: Path, cache_root: Path, graph_override: str | None = None,
             q: float = 0.9, schema: str = "full", embeddings: str = "fixed_random", variant: str | None = None,
             lr: float | None = None):
    import torch
    from pcgnn import provenance
    from pcgnn.metrics import fold_metrics
    from pcgnn.model import RGCNLit
    from pcgnn.preprocess import ensure_preprocessed
    from pcgnn.runner import seed_everything
    from pcgnn.train import predict_proba, train

    base = base_run(task, schema, s)
    sel = "exp-1k-nested" if q == 0.9 else f"exp-1k-nested-{q}"
    gdir = Path(base.data_root) / f"{sel}-{schema}" / task / f"meds_{base.num_patients}_{s}_fold{k}"
    if graph_override:          # validation: the current (non-nested) graph must reproduce mimic_final
        gdir = Path(graph_override)
    assert Path(f"{gdir}.done").exists(), gdir
    run = dataclasses.replace(base, graph_dir=str(gdir), model=dataclasses.replace(base.model, embeddings=embeddings))
    if variant:
        for part, changes in VARIANTS[variant]:
            run = dataclasses.replace(run, **{part: dataclasses.replace(getattr(run, part), **changes)})
    if lr is not None:
        run = dataclasses.replace(run, train=dataclasses.replace(run.train, lr=lr))
    if run.model.name == "gcn_lit":
        assert lr is not None, "the gcn variants need --lr"

    out = out_root / f"{task}__{schema}__nested__s{s}__fold{k}"
    if (out / "done").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    provenance.write(out / "provenance.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(run.seed)
    cache = ensure_preprocessed(run, cache_root, device)
    data, node, y, meta = load_graph_partial(run, cache)
    fold = json.loads((ROOT / "folds" / task / f"n{run.num_patients}_s{s}_10fold_seed77.json").read_text())["folds"][k]
    tr, va, te = (np.asarray(fold[x]) for x in ("train", "val", "test"))
    has = lambda idx: idx[node[idx] >= 0]
    (out / "graph_meta.json").write_text(json.dumps({**meta, "cache_dir": str(cache), "graph_dir": run.graph_dir,
                                                      "patients_without_node": int((node < 0).sum())}, indent=2))
    data = data.to(device)
    t = lambda a: torch.as_tensor(a, device=device)
    yt = t(y)
    gen = torch.Generator().manual_seed(run.seed * 1000 + k)
    torch.manual_seed(run.seed * 1000 + k)
    t0 = time.time()
    model = RGCNLit(data.num_nodes, data.num_relations, 1, data.is_code.cpu(), run.model, run.features, gen,
                    patient_dim=data.patient_x.shape[1] if hasattr(data, "patient_x") else 0,
                    is_patient=data.is_patient.cpu()).to(device)
    trh, vah = has(tr), has(va)
    result = train(model, data, t(node[trh]), yt[trh], t(node[vah]), yt[vah], run.train, True)
    proba = np.tile([1 - y[tr].mean(), y[tr].mean()], (len(te), 1))
    te_in = node[te] >= 0
    if te_in.any():
        proba[te_in] = predict_proba(model, data, t(node[te[te_in]]), True).cpu().numpy()
    m = fold_metrics(y[te], proba, run.classes)
    m.insert(0, "fold", k)
    m.to_csv(out / "metrics.csv", index=False)
    p = pd.DataFrame(proba, columns=[f"p_{c}" for c in run.classes])
    p.insert(0, "y_true", y[te]); p.insert(0, "position", te); p.insert(0, "fold", k)
    p.to_csv(out / "predictions.csv", index=False)
    (out / "costs.json").write_text(json.dumps({"duration_s": time.time() - t0, "epochs": result.epochs,
                                                "best_epoch": result.best_epoch, "best_val_loss": result.best_val_loss,
                                                "test_without_node": int((~te_in).sum()), "variant": variant,
                                                "model": dataclasses.asdict(run.model),
                                                "train": dataclasses.asdict(run.train),
                                                "features": dataclasses.asdict(run.features)}))
    (out / "done").touch()
    f1 = m.query("metric == 'f1' and scope == 'macro'")["value"].item()
    print(f"{task} s{s} fold{k}: macro-F1 {f1:.3f}, best epoch {result.best_epoch}, {time.time() - t0:.0f} s", flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--task", required=True)
    a.add_argument("--subsamples", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    a.add_argument("--schema", default="full", choices=["full", "partial", "base"])
    a.add_argument("--embeddings", default="fixed_random", choices=["fixed_random", "learnable_code"],
                   help="node starting vectors; learnable_code -> runs/mimic_nested_learnable_code[_q<q>] (same graphs and caches)")
    a.add_argument("--quantile", type=float, default=0.9,
                   help="SHAP retention quantile of the nested selection (0.9 = top 10%%; others -> runs/mimic_nested_q<q>)")
    a.add_argument("--variant", choices=sorted(VARIANTS),
                   help="one setting (VARIANTS) -> runs/mimic_nested_variants/<variant>[_<embeddings>][_q<q>]")
    a.add_argument("--lr", type=float, help="learning rate (required for the GCN variants)")
    a.add_argument("--validate-current", action="store_true",
                   help="run on the current top-10%% Full graph (exp-1k-0.9-full) into runs/mimic_nested_validation")
    a = a.parse_args()
    import os
    os.chdir(ROOT)
    for s in a.subsamples:
        for k in a.folds:
            if a.validate_current:
                vroot = ROOT / ("runs/mimic_nested_validation" + ("" if a.embeddings == "fixed_random" else f"_{a.embeddings}"))
                b = base_run(a.task, a.schema, s)
                run_fold(a.task, s, k, vroot, ROOT / "cache/preprocessed",
                         graph_override=str(Path(b.data_root) / f"exp-1k-0.9-{a.schema}" / a.task / f"meds_{b.num_patients}_{s}"), schema=a.schema,
                         embeddings=a.embeddings)
            else:
                name = "runs/mimic_nested" + ("" if a.embeddings == "fixed_random" else f"_{a.embeddings}")
                if a.variant:
                    name = f"runs/mimic_nested_variants/{a.variant}" + ("" if a.embeddings == "fixed_random" else f"_{a.embeddings}")
                root = ROOT / (name if a.quantile == 0.9 else f"{name}_q{a.quantile}")
                run_fold(a.task, s, k, root, ROOT / "cache/preprocessed", q=a.quantile, schema=a.schema,
                         embeddings=a.embeddings, variant=a.variant, lr=a.lr)


if __name__ == "__main__":
    main()
