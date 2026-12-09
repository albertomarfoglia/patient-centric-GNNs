"""NEUROVASC (Suppl. Table S17): RGCN2+Lit on MEDS-RDF-Base, -Partial and -Full, ten seeds each.

Uses the first-submission training pipeline (legacy/: RGCNNet, lr 5e-3, embedding and hidden
dimension 32, literal text encoding on, StratifiedKFold(10, shuffle=True, random_state=77) over
the graph nodes, one ninth of each training partition held out for validation), seeding Python,
NumPy and PyTorch before each training run. Input: the graphs of prep/neurovasc/prepare.py
(<repo>/data/neurovasc/exports/<schema>, or NEUROVASC_DATA).
Outputs:
  processed_data/nv-<schema>-text/                 preprocessed graph (once per schema)
  results/meds/RGCNNet/nv-<schema>-text-s<seed>/   per-fold predictions and metrics

    CUDA_VISIBLE_DEVICES=0 python experiments/neurovasc_seeded.py full 0 1 2 3 4 5 6 7 8 9
"""
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("NEUROVASC_DATA", ROOT / "data" / "neurovasc")).resolve()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "legacy"))  # first-submission modules, imported under their original names

import numpy as np  # noqa: E402
import torch  # noqa: E402

from configs.datasets.neurovasc import NeurovascConfig  # noqa: E402
from configs.experiment import ExperimentConfig  # noqa: E402
from configs.formats.MEDSFormat import MEDSFormat  # noqa: E402
from configs.model import ModelConfig  # noqa: E402
from models.multiclass.rgcn import RGCNNet  # noqa: E402
from pipelines.preprocess_pipeline import run_preprocess_pipeline  # noqa: E402
from pipelines.train_pipeline import run_train_pipeline  # noqa: E402


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_cfg(schema: str, task: str) -> NeurovascConfig:
    cfg = NeurovascConfig(
        source_dir=DATA / "exports" / schema,
        num_patients=10000,
        name="neurovasc",
        task=task,
        classes=["BackHome", "Rehab", "Death"],
    )
    cfg.processed_dir = Path("processed_data") / f"nv-{schema}-text"
    return cfg


def main():
    schema = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]]
    assert schema in {"base", "partial", "full"}
    model_cfg = ModelConfig(lr=5e-3, embed_dim=32, hidden_dim=32)
    exp_cfg = ExperimentConfig(folds=10, dataset_samples=1, time_option="TS", include_text=True,
                               data_mode=MEDSFormat(), model_type=RGCNNet)

    proc = Path("processed_data") / f"nv-{schema}-text"
    if not (proc / "meds_TS_relations_10000.npy").exists():
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        text_model = SentenceTransformer("all-MiniLM-L6-v2", device=device, cache_folder="__pycache__")
        run_preprocess_pipeline(make_cfg(schema, f"nv-{schema}-text"), exp_cfg, text_model=text_model)

    for seed in seeds:
        task = f"nv-{schema}-text-s{seed}"
        if (Path("results/meds/RGCNNet") / task / "metrics_TS_10000_mean_std.csv").exists():
            print(f"skip {task}")
            continue
        print(f"\n=== {task} ===\n", flush=True)
        seed_all(seed)
        run_train_pipeline(make_cfg(schema, task), model_cfg, exp_cfg)


if __name__ == "__main__":
    main()
