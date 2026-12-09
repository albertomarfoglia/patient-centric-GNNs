"""Convert a MEDS-RDF graph (N-Triples) into the arrays used by the model.

Graph construction is the same as in the first submission
(``generation/preprocess_lazy.py``):
  * ``meds:hasSubject`` triples are reversed (subject -> event); the loader
    later reverses every triple, so messages flow event -> subject,
    code -> event and class -> instance;
  * literal-valued ``meds:numericValue`` and ``meds:time`` triples (and the
    text properties when text is enabled) become node features instead of edges;
  * every other triple, including other literal-valued ones, becomes an edge.

Only the storage of literal features is configurable (``FeatureConfig``):
``literal_mode='legacy_shared'`` reproduces the original single numeric slot
(finding F2); ``'separate'`` keeps time and value apart; ``'separate_scaled'``
also quantile-scales the numeric values (pooled over all values);
``'scaled_no_time'`` scales the values in the same way and drops ``meds:time``;
``'scaled_relative'`` scales the values and uses the time relative to the
patient's prediction time (hours, quantile-scaled).

The output is cached under a key derived from the inputs and the feature
settings, written atomically, and guarded by a file lock so that parallel
workers never build or overwrite the same cache entry.
"""

from __future__ import annotations

import fcntl
import gzip
import json
import logging
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from rdflib.plugins.parsers.ntriples import W3CNTriplesParser
from sklearn.preprocessing import QuantileTransformer

from .config import RunConfig

log = logging.getLogger(__name__)

ONTO = "https://teamheka.github.io/meds-ontology#"
HAS_SUBJECT = ONTO + "hasSubject"
HAS_CODE = ONTO + "hasCode"
NUMERIC_VALUE = ONTO + "numericValue"
TIME = ONTO + "time"
TEXT_PROPS = {ONTO + "codeString", ONTO + "codeDescription"}
CODE_IRI_PREFIX = "https://teamheka.github.io/meds-data/code/"

ARRAYS = ("triples", "value", "time", "text")


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #

class _Collect:
    def __init__(self):
        self.items: list[tuple[str, str, str]] = []

    def triple(self, s, p, o):
        self.items.append((str(s), str(p), str(o)))


def iter_triples(graph_dir: Path):
    """Yield (subject, predicate, object) strings from every .nt / .nt.gz file,
    in sorted file order."""
    files = sorted(graph_dir.glob("*.nt.gz")) + sorted(graph_dir.glob("*.nt"))
    if not files:
        raise FileNotFoundError(f"no .nt or .nt.gz files in {graph_dir}")
    for path in files:
        sink = _Collect()
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as fh:
            W3CNTriplesParser(sink=sink).parse(fh)
        yield from sink.items


# --------------------------------------------------------------------------- #
# Building
# --------------------------------------------------------------------------- #

def _timestamp(lexical: str) -> float:
    try:
        return datetime.strptime(lexical, "%Y-%m-%dT%H:%M:%S").timestamp()
    except ValueError:
        return float("nan")


def _float(lexical: str) -> float:
    try:
        return float(lexical)
    except ValueError:
        return float("nan")


def _timestamp_utc(lexical: str) -> float:
    """Seconds since the epoch, reading the (naive) xsd:dateTime as UTC."""
    try:
        return datetime.strptime(lexical, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return float("nan")


EVENT_IRI_PREFIX = "https://teamheka.github.io/meds-data/event/"


def _event_subject(iri: str) -> int | None:
    """Subject id encoded in a meds2rdf event IRI (``event/<subject>_<row>``)."""
    if not iri.startswith(EVENT_IRI_PREFIX):
        return None
    sid = iri[len(EVENT_IRI_PREFIX):].split("_", 1)[0]
    return int(sid) if sid.isdigit() else None


def labels_dir_for(run: RunConfig) -> Path:
    """MEDS label folder of the run's cohort, derived from ``labels_path``:
    ``<root>/<task>/labels/<file>.joblib`` -> ``<root>/<task>/meds/<subsample>/MEDS_cohort/labels``."""
    return Path(run.labels_path).parent.parent / "meds" / str(run.subsample) / "MEDS_cohort" / "labels"


def prediction_times(run: RunConfig) -> dict[int, float]:
    """subject_id -> prediction time (seconds since the epoch, UTC) from the MEDS labels."""
    import pandas as pd

    files = sorted(labels_dir_for(run).glob("**/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no MEDS label files under {labels_dir_for(run)}")
    df = pd.concat([pd.read_parquet(p, columns=["subject_id", "prediction_time"]) for p in files])
    if df.subject_id.duplicated().any():
        raise ValueError(f"{labels_dir_for(run)}: more than one prediction time per subject")
    pt = pd.to_datetime(df.prediction_time).dt.tz_localize("UTC") if df.prediction_time.dt.tz is None \
        else pd.to_datetime(df.prediction_time).dt.tz_convert("UTC")
    return dict(zip(df.subject_id.astype(int), pt.map(lambda x: x.timestamp())))


def _relative_hours(time_arr: np.ndarray, ent: dict[str, int], run: RunConfig) -> np.ndarray:
    """Absolute UTC seconds -> hours relative to the patient's prediction time.

    Raises if an event lies after its patient's prediction time (leakage) or
    belongs to a subject without a prediction time. Timed nodes that are not
    events keep no time.
    """
    pred = prediction_times(run)
    out = np.full_like(time_arr, np.nan)
    after = missing = 0
    for iri, i in ent.items():
        if np.isnan(time_arr[i]):
            continue
        sid = _event_subject(iri)
        if sid is None:
            continue
        if sid not in pred:
            missing += 1
            continue
        h = (time_arr[i] - pred[sid]) / 3600.0
        after += h > 0
        out[i] = h
    if missing:
        raise ValueError(f"{run.run_id}: {missing} timed events of subjects without a prediction time")
    if after:
        raise ValueError(f"{run.run_id}: {after} events after their prediction time (leakage)")
    return out


def _quantile(seed: int) -> QuantileTransformer:
    # scikit-learn fits the quantiles on a random subsample of 10,000 values;
    # the first submission left it unseeded, so its time scaling varied
    # slightly between runs. Here the subsample is seeded.
    return QuantileTransformer(output_distribution="uniform", random_state=seed)


def _patient_features(ent: dict[str, int], value_arr: np.ndarray, timed: set[int],
                      ev_subject: dict[int, int], ev_code: dict[int, str], seed: int,
                      use_count: bool = True, use_static: bool = True):
    """Patient-level features for literal_mode "scaled_no_time_patient".

    Static events (no meds:time) are patient attributes: a numeric value
    (e.g. MEDS_BIRTH -> age) becomes a column quantile-scaled over the patients
    that have it (0 elsewhere) and is removed from the event's value slot; a
    static code without a value (e.g. GENDER//F) becomes a 0/1 column. Column 0
    is log(1 + number of timed events), quantile-scaled over patients.
    use_count / use_static select the parts (ablations "_static" / "_count");
    without use_static, static events keep their value and stay ordinary events.
    Returns (value_arr without the moved static values, matrix (nodes x k),
    column names). Rows of non-subject nodes are zero."""
    events = [i for iri, i in ent.items() if iri.startswith(EVENT_IRI_PREFIX) and i in ev_subject]
    subjects = np.array(sorted(set(ev_subject.values())), dtype=int)
    n_timed = dict.fromkeys(subjects.tolist(), 0)
    numeric: dict[str, dict[int, float]] = {}
    present: dict[str, set[int]] = {}
    for e in events:
        s = ev_subject[e]
        if e in timed:
            n_timed[s] += 1
            continue
        if not use_static:
            continue
        code = ev_code.get(e, "unknown").removeprefix(CODE_IRI_PREFIX)
        if not np.isnan(value_arr[e]):
            numeric.setdefault(code, {})[s] = float(value_arr[e])
            value_arr[e] = np.nan          # moved to the patient node, not duplicated
        else:
            present.setdefault(code, set()).add(s)

    first = 1 if use_count else 0
    cols = (["log_n_timed_events"] if use_count else []) + [f"value:{c}" for c in sorted(numeric)] \
        + [f"has:{c}" for c in sorted(present)]
    out = np.zeros((len(ent), len(cols)), dtype=np.float32)

    def scaled(x: np.ndarray) -> np.ndarray:
        if len(np.unique(x)) < 2:
            return np.full_like(x, 0.5)
        return _quantile(seed).fit_transform(x.reshape(-1, 1)).ravel()

    if use_count:
        out[subjects, 0] = scaled(np.log1p(np.array([n_timed[s] for s in subjects], dtype=np.float64)))
    for j, c in enumerate(sorted(numeric), start=first):
        ids = np.array(list(numeric[c]), dtype=int)
        out[ids, j] = scaled(np.array([numeric[c][s] for s in ids]))
    for j, c in enumerate(sorted(present), start=first + len(numeric)):
        out[np.array(sorted(present[c]), dtype=int), j] = 1.0
    return value_arr, out, cols


def build_arrays(run: RunConfig) -> dict:
    f = run.features
    ent: dict[str, int] = {}
    rel: dict[str, int] = {}
    value: list[float] = []
    time: list[float] = []
    text: list[list[str]] = []
    legacy_time_ids: list[int] = []
    triples: list[tuple[int, int, int]] = []
    patient_mode = f.literal_mode.startswith("scaled_no_time_patient")
    timed: set[int] = set()                 # events with a meds:time triple
    ev_subject: dict[int, int] = {}         # event node -> subject node
    ev_code: dict[int, str] = {}            # event node -> code IRI

    def node(iri: str) -> int:
        idx = ent.get(iri)
        if idx is None:
            idx = ent[iri] = len(ent)
            value.append(np.nan)
            time.append(np.nan)
            text.append([])
        return idx

    for h, r, t in iter_triples(Path(run.graph_dir)):
        if r == HAS_SUBJECT:
            h, t = t, h
        h_id, t_id = node(h), node(t)  # literal objects become nodes, as originally
        r_id = rel.setdefault(r, len(rel))
        if patient_mode:
            if r == HAS_SUBJECT:       # reversed above: h = subject, t = event
                ev_subject[t_id] = h_id
            elif r == HAS_CODE:
                ev_code[h_id] = t
            elif r == TIME:
                timed.add(h_id)

        if r == NUMERIC_VALUE:
            value[h_id] = _float(t)
            continue
        if r == TIME:
            ts = _timestamp(t)
            if f.literal_mode == "legacy_shared":
                value[h_id] = ts          # shared slot: later literals overwrite it
                legacy_time_ids.append(h_id)
            elif f.literal_mode == "scaled_relative":
                time[h_id] = _timestamp_utc(t)   # made relative after the pass
            elif not f.literal_mode.startswith("scaled_no_time"):
                time[h_id] = ts
            # scaled_no_time(_patient): the time is dropped (still not an edge, as in all modes)
            continue
        if r in TEXT_PROPS and f.include_text:
            if f.text_mode == "legacy_last":
                text[h_id] = [t]
            else:
                text[h_id].append(t)
            continue
        triples.append((h_id, r_id, t_id))

    value_arr = np.asarray(value, dtype=np.float64)
    time_arr = np.asarray(time, dtype=np.float64)

    if f.literal_mode == "scaled_relative":
        time_arr = _relative_hours(time_arr, ent, run)

    if f.time_scaling == "quantile":
        if f.literal_mode == "legacy_shared":
            # As originally: every slot registered by a time triple is rescaled,
            # including those later overwritten by a numeric value (F2).
            ids = np.asarray(legacy_time_ids, dtype=int)
            if len(ids):
                value_arr[ids] = _quantile(run.seed).fit_transform(
                    value_arr[ids].reshape(-1, 1)).ravel()
        else:
            mask = ~np.isnan(time_arr)
            if mask.any():
                time_arr[mask] = _quantile(run.seed).fit_transform(
                    time_arr[mask].reshape(-1, 1)).ravel()

    patient, patient_cols = None, None
    if patient_mode:
        # Before the value scaling, so that the moved static values do not enter it.
        value_arr, patient, patient_cols = _patient_features(
            ent, value_arr, timed, ev_subject, ev_code, run.seed,
            use_count=not f.literal_mode.endswith("_static"), use_static=not f.literal_mode.endswith("_count"))

    if f.literal_mode in ("separate_scaled", "scaled_relative") or f.literal_mode.startswith("scaled_no_time"):
        # Numeric values on one common [0, 1] scale (rank among all values),
        # independent of time_scaling.
        mask = ~np.isnan(value_arr)
        if mask.any():
            value_arr[mask] = _quantile(run.seed).fit_transform(
                value_arr[mask].reshape(-1, 1)).ravel()

    return {
        "entities": ent,
        "relations": rel,
        "triples": np.asarray(triples, dtype=np.int64).reshape(-1, 3),
        "value": value_arr.astype(np.float32),
        "time": time_arr.astype(np.float32),
        "text": [" | ".join(x) if x else None for x in text],
        "patient": patient,
        "patient_columns": patient_cols,
    }


def encode_text(texts: list[str | None], run: RunConfig, device: str) -> np.ndarray:
    """MiniLM sentence embeddings projected to ``embed_dim`` by a fixed random
    linear map (seeded), as in the first submission (where it was unseeded)."""
    from sentence_transformers import SentenceTransformer

    out = np.zeros((len(texts), run.model.embed_dim), dtype=np.float32)
    valid = [i for i, t in enumerate(texts) if t is not None]
    if not valid:
        return out
    encoder = SentenceTransformer(run.features.text_model, device=device)
    emb = encoder.encode([texts[i] for i in valid], batch_size=256, convert_to_numpy=True)
    gen = torch.Generator().manual_seed(run.seed)
    proj = torch.nn.Linear(run.features.text_dim, run.model.embed_dim)
    with torch.no_grad():
        bound = 1 / np.sqrt(run.features.text_dim)  # PyTorch's default Linear init, seeded
        proj.weight.uniform_(-bound, bound, generator=gen)
        proj.bias.uniform_(-bound, bound, generator=gen)
        out[valid] = proj(torch.from_numpy(emb).float()).numpy()
    return out


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #

@contextmanager
def _lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def cache_dir(run: RunConfig, cache_root: Path) -> Path:
    return cache_root / run.task / f"{run.schema}__{run.pruning}__s{run.subsample}__{run.preprocess_key}"


def ensure_preprocessed(run: RunConfig, cache_root: Path, device: str) -> Path:
    """Return the cache directory for ``run``, building it if needed."""
    out = cache_dir(run, cache_root)
    if (out / "DONE").exists():
        return out
    with _lock(out.with_suffix(".lock")):
        if (out / "DONE").exists():  # built by another worker while we waited
            return out
        log.info("preprocessing %s -> %s", run.graph_dir, out)
        arrays = build_arrays(run)
        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        np.save(tmp / "triples.npy", arrays["triples"])
        np.save(tmp / "value.npy", arrays["value"])
        np.save(tmp / "time.npy", arrays["time"])
        if run.features.include_text:
            np.save(tmp / "text.npy", encode_text(arrays["text"], run, device))
        if arrays.get("patient") is not None:
            np.save(tmp / "patient.npy", arrays["patient"])
        for name in ("entities", "relations"):
            with open(tmp / f"{name}.tsv", "w") as fh:
                fh.writelines(f"{i}\t{iri}\n" for iri, i in arrays[name].items())
        meta = {
            "graph_dir": run.graph_dir, "labels_path": run.labels_path,
            "features": run.to_dict()["features"], "seed": run.seed,
            "num_entities": len(arrays["entities"]), "num_relations": len(arrays["relations"]),
            "num_edges": int(len(arrays["triples"])),
            "num_code_nodes": sum(i.startswith(CODE_IRI_PREFIX) for i in arrays["entities"]),
        }
        if arrays.get("patient_columns") is not None:
            meta["patient_columns"] = arrays["patient_columns"]
        (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
        (tmp / "DONE").touch()
        shutil.rmtree(out, ignore_errors=True)
        tmp.rename(out)
    return out
