"""Literal encodings (finding F2) on a tiny hand-written graph.

  * legacy_shared:   the value overwrites the time slot; the time is lost.
  * separate:        time quantile-scaled, values unscaled.
  * separate_scaled: time as in "separate"; values quantile-scaled to [0, 1],
                     order preserved.
  * scaled_no_time:  values as in "separate_scaled"; no time at all.
Run:  python -m pytest -q tests/test_literal_modes.py
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from pcgnn.config import ExperimentSpec, ModelConfig

ROOT = Path(__file__).resolve().parents[1]
O = "https://teamheka.github.io/meds-ontology#"
D = "https://teamheka.github.io/meds-data/"
XSD = "http://www.w3.org/2001/XMLSchema#"

# (event, value or None, time); event e4 has no time.
EVENTS = [("e1", 0.7, "2110-01-01T00:00:00"), ("e2", 78.0, "2120-06-01T00:00:00"),
          ("e3", 8445.0, "2130-01-01T00:00:00"), ("e4", 15.0, None),
          ("e5", None, "2140-01-01T00:00:00")]


@pytest.fixture(scope="module")
def graph_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("g")
    lines = []
    for e, v, t in EVENTS:
        lines.append(f"<{D}event/{e}> <{O}hasSubject> <{D}subject/0> .")
        lines.append(f"<{D}event/{e}> <{O}hasCode> <{D}code/LAB_1> .")
        if t is not None:
            lines.append(f'<{D}event/{e}> <{O}time> "{t}"^^<{XSD}dateTime> .')
        if v is not None:
            lines.append(f'<{D}event/{e}> <{O}numericValue> "{v}"^^<{XSD}double> .')
    (d / "part-00000.nt").write_text("\n".join(lines) + "\n")
    return d


def _arrays(graph_dir, mode):
    from pcgnn.preprocess import build_arrays
    run = ExperimentSpec.load(ROOT / "experiments/mimic_final.yaml").expand()[0]
    run = dataclasses.replace(run, graph_dir=str(graph_dir),
                              features=dataclasses.replace(run.features, literal_mode=mode, include_text=False))
    a = build_arrays(run)
    idx = [a["entities"][f"{D}event/{e}"] for e, _, _ in EVENTS]
    return a["value"][idx], a["time"][idx]


def test_final_spec_uses_scaled_no_time():
    runs = ExperimentSpec.load(ROOT / "experiments/mimic_final.yaml").expand()
    assert len(runs) == 275
    assert {r.features.literal_mode for r in runs} == {"scaled_no_time"}


def test_separate_scaled_keeps_time_and_scales_values(graph_dir):
    v_sep, t_sep = _arrays(graph_dir, "separate")
    v_sc, t_sc = _arrays(graph_dir, "separate_scaled")
    # Time channel identical to "separate".
    np.testing.assert_array_equal(np.isnan(t_sc), np.isnan(t_sep))
    np.testing.assert_allclose(t_sc[~np.isnan(t_sc)], t_sep[~np.isnan(t_sep)])
    # "separate" leaves values raw; "separate_scaled" maps them into [0, 1], same order.
    raw = np.array([0.7, 78.0, 8445.0, 15.0, np.nan], dtype=np.float32)
    np.testing.assert_allclose(v_sep, raw, equal_nan=True)
    m = ~np.isnan(raw)
    assert np.array_equal(np.isnan(v_sc), ~m)
    assert v_sc[m].min() >= 0.0 and v_sc[m].max() <= 1.0
    assert list(np.argsort(v_sc[m])) == list(np.argsort(raw[m]))


def test_scaled_no_time_drops_time_keeps_scaled_values(graph_dir):
    v_sc, _ = _arrays(graph_dir, "separate_scaled")
    v_nt, t_nt = _arrays(graph_dir, "scaled_no_time")
    assert np.isnan(t_nt).all()
    np.testing.assert_allclose(v_nt, v_sc, equal_nan=True)


def test_legacy_shared_loses_time_of_valued_events(graph_dir):
    v_leg, t_leg = _arrays(graph_dir, "legacy_shared")
    assert np.isnan(t_leg).all()
    assert not np.isnan(v_leg[4])  # e5: time only, the time sits in the value slot


def test_model_has_time_channel():
    from pcgnn.config import FeatureConfig
    from pcgnn.model import NodeInput
    g = torch.Generator().manual_seed(0)
    is_code = torch.zeros(3, dtype=torch.bool)
    for mode, has_time in [("legacy_shared", False), ("separate", True), ("separate_scaled", True),
                           ("scaled_no_time", False), ("scaled_relative", True)]:
        m = NodeInput(3, is_code, ModelConfig(), FeatureConfig(literal_mode=mode, include_text=False), g)
        assert hasattr(m, "time_proj") == has_time


# --------------------------------------------------------------------------- #
# scaled_relative: time relative to the patient's prediction time
# --------------------------------------------------------------------------- #

def _relative_setup(tmp_path, future=False):
    """Two subjects; subject 0 predicted at 2110-01-02 00:00, subject 1 at 2150-06-01 12:00.
    Returns a run whose graph and MEDS labels follow the real directory layout."""
    import pandas as pd
    task = tmp_path / "task"
    g = tmp_path / "graph"; g.mkdir()
    lab = task / "meds" / "0" / "MEDS_cohort" / "labels" / "train"; lab.mkdir(parents=True)
    (task / "labels").mkdir()
    pd.DataFrame({"subject_id": [0, 1],
                  "prediction_time": pd.to_datetime(["2110-01-02 00:00:00", "2150-06-01 12:00:00"]),
                  "boolean_value": [0, 1]}).to_parquet(lab / "0.parquet")
    ev = [("0_1", 0, 7.0, "2110-01-01T18:00:00"),    # 6 h before prediction
          ("0_2", 0, None, "2110-01-01T23:00:00"),   # 1 h before
          ("1_3", 1, 3.0, "2150-06-01T00:00:00"),    # 12 h before
          ("1_4", 1, None, "2150-06-01T12:00:00" if not future else "2150-06-01T13:00:00")]
    lines = []
    for e, s, v, t in ev:
        lines.append(f"<{D}event/{e}> <{O}hasSubject> <{D}subject/{s}> .")
        lines.append(f'<{D}event/{e}> <{O}time> "{t}"^^<{XSD}dateTime> .')
        if v is not None:
            lines.append(f'<{D}event/{e}> <{O}numericValue> "{v}"^^<{XSD}double> .')
    (g / "part-00000.nt").write_text("\n".join(lines) + "\n")
    run = ExperimentSpec.load(ROOT / "experiments/mimic_final.yaml").expand()[0]
    run = dataclasses.replace(run, graph_dir=str(g), labels_path=str(task / "labels" / "y_0.joblib"), subsample=0,
                              features=dataclasses.replace(run.features, literal_mode="scaled_relative",
                                                           include_text=False, time_scaling="none"))
    return run, [e for e, *_ in ev]


def test_scaled_relative_hours_before_prediction(tmp_path):
    from pcgnn.preprocess import build_arrays
    run, events = _relative_setup(tmp_path)
    a = build_arrays(run)
    t = a["time"][[a["entities"][f"{D}event/{e}"] for e in events]]
    np.testing.assert_allclose(t, [-6.0, -1.0, -12.0, 0.0])   # same scale for both patients


def test_scaled_relative_rejects_events_after_prediction(tmp_path):
    from pcgnn.preprocess import build_arrays
    run, _ = _relative_setup(tmp_path, future=True)
    with pytest.raises(ValueError, match="leakage"):
        build_arrays(run)


def test_scaled_relative_quantile_scaling(tmp_path):
    from pcgnn.preprocess import build_arrays
    run, events = _relative_setup(tmp_path)
    run = dataclasses.replace(run, features=dataclasses.replace(run.features, time_scaling="quantile"))
    a = build_arrays(run)
    t = a["time"][[a["entities"][f"{D}event/{e}"] for e in events]]
    assert t.min() >= 0 and t.max() <= 1
    assert list(np.argsort(t)) == [2, 0, 1, 3]   # -12 < -6 < -1 < 0


# --------------------------------------------------------------------------- #
# scaled_no_time_patient: static events and the number of events on the patient
# --------------------------------------------------------------------------- #

def _patient_graph(tmp_path):
    """Subject 0: age 80 (static), GENDER//F (static), 3 timed events.
    Subject 1: age 30 (static), 1 timed event."""
    g = tmp_path / "pg"; g.mkdir()
    ev = [("0_0", 0, "MEDS_BIRTH", 80.0, None), ("0_1", 0, "GENDER_F", None, None),
          ("0_2", 0, "LAB_1", 5.0, "2110-01-01T00:00:00"), ("0_3", 0, "LAB_1", 7.0, "2110-01-02T00:00:00"),
          ("0_4", 0, "DX_1", None, "2110-01-03T00:00:00"),
          ("1_0", 1, "MEDS_BIRTH", 30.0, None), ("1_1", 1, "LAB_1", 6.0, "2150-01-01T00:00:00")]
    lines = []
    for e, s, c, v, t in ev:
        lines.append(f"<{D}event/{e}> <{O}hasSubject> <{D}subject/{s}> .")
        lines.append(f"<{D}event/{e}> <{O}hasCode> <{D}code/{c}> .")
        if t is not None:
            lines.append(f'<{D}event/{e}> <{O}time> "{t}"^^<{XSD}dateTime> .')
        if v is not None:
            lines.append(f'<{D}event/{e}> <{O}numericValue> "{v}"^^<{XSD}double> .')
    (g / "part-00000.nt").write_text("\n".join(lines) + "\n")
    return g


def _patient_arrays(g, mode):
    from pcgnn.preprocess import build_arrays
    run = ExperimentSpec.load(ROOT / "experiments/mimic_final.yaml").expand()[0]
    run = dataclasses.replace(run, graph_dir=str(g),
                              features=dataclasses.replace(run.features, literal_mode=mode, include_text=False))
    return build_arrays(run)


def test_scaled_no_time_patient_moves_static_events_to_patient(tmp_path):
    a = _patient_arrays(_patient_graph(tmp_path), "scaled_no_time_patient")
    E = a["entities"]; P = a["patient"]
    assert a["patient_columns"] == ["log_n_timed_events", "value:MEDS_BIRTH", "has:GENDER_F"]
    s0, s1 = E[f"{D}subject/0"], E[f"{D}subject/1"]
    # More timed events and older patient -> higher rank; female indicator only for subject 0.
    assert P[s0, 0] > P[s1, 0] and P[s0, 1] > P[s1, 1]
    assert P[s0, 2] == 1.0 and P[s1, 2] == 0.0
    assert P[[s0, s1]].min() >= 0 and P[[s0, s1]].max() <= 1
    # Only subject rows are non-zero.
    others = [i for iri, i in E.items() if i not in (s0, s1)]
    assert not P[others].any()
    # The age left the event's value slot; time is not used.
    assert np.isnan(a["value"][E[f"{D}event/0_0"]]) and np.isnan(a["time"]).all()


def test_scaled_no_time_patient_timed_values_as_scaled_no_time(tmp_path):
    g = _patient_graph(tmp_path)
    a = _patient_arrays(g, "scaled_no_time_patient")
    b = _patient_arrays(g, "scaled_no_time")
    assert b.get("patient") is None
    timed = [f"{D}event/{e}" for e in ("0_2", "0_3", "1_1")]
    va = a["value"][[a["entities"][e] for e in timed]]
    vb = b["value"][[b["entities"][e] for e in timed]]
    # Same order and range; only the pool differs (the ages are no longer in it).
    assert list(np.argsort(va)) == list(np.argsort(vb)) and va.min() >= 0 and va.max() <= 1
    np.testing.assert_array_equal(a["triples"], b["triples"])


def test_model_patient_projection():
    from pcgnn.config import FeatureConfig
    from pcgnn.model import NodeInput
    g = torch.Generator().manual_seed(0)
    is_code = torch.zeros(3, dtype=torch.bool)
    m = NodeInput(3, is_code, ModelConfig(), FeatureConfig(literal_mode="scaled_no_time_patient", include_text=False), g, 3)
    assert hasattr(m, "patient_proj") and not hasattr(m, "time_proj")
    with pytest.raises(ValueError):
        NodeInput(3, is_code, ModelConfig(), FeatureConfig(literal_mode="scaled_no_time_patient", include_text=False), g)
    # Other modes ignore patient_dim and keep their parameters.
    m2 = NodeInput(3, is_code, ModelConfig(), FeatureConfig(literal_mode="scaled_no_time", include_text=False), g, 3)
    assert not hasattr(m2, "patient_proj")


def test_zero_patient_embeddings():
    """Patient nodes start from zero; every other node keeps its fixed_random vector."""
    from pcgnn.config import FeatureConfig
    from pcgnn.model import NodeInput
    is_code = torch.tensor([False, True, False, False, False])
    is_patient = torch.tensor([True, False, False, True, False])
    feats = FeatureConfig(literal_mode="scaled_no_time", include_text=False)
    ref = NodeInput(5, is_code, ModelConfig(embeddings="fixed_random"), feats, torch.Generator().manual_seed(7))
    zp = NodeInput(5, is_code, ModelConfig(embeddings="fixed_random_zero_patient"), feats,
                   torch.Generator().manual_seed(7), is_patient=is_patient)
    assert torch.all(zp.base[is_patient] == 0)
    torch.testing.assert_close(zp.base[~is_patient], ref.base[~is_patient])
    assert not any(p is zp.base for p in zp.parameters())        # still fixed, not trained
    with pytest.raises(ValueError):
        NodeInput(5, is_code, ModelConfig(embeddings="fixed_random_zero_patient"), feats, torch.Generator().manual_seed(7))


def test_patient_feature_ablations(tmp_path):
    """_static: only static attributes (no count); _count: only the count, static
    events keep their value as ordinary events."""
    g = _patient_graph(tmp_path)
    st = _patient_arrays(g, "scaled_no_time_patient_static")
    ct = _patient_arrays(g, "scaled_no_time_patient_count")
    full = _patient_arrays(g, "scaled_no_time_patient")
    assert st["patient_columns"] == ["value:MEDS_BIRTH", "has:GENDER_F"]
    assert ct["patient_columns"] == ["log_n_timed_events"]
    E = full["entities"]; s0 = E[f"{D}subject/0"]; birth = E[f"{D}event/0_0"]
    np.testing.assert_allclose(st["patient"][s0], full["patient"][s0, 1:])
    np.testing.assert_allclose(ct["patient"][s0], full["patient"][s0, :1])
    assert np.isnan(st["value"][birth]) and not np.isnan(ct["value"][birth])   # moved vs kept


def test_patient_static_without_static_events(tmp_path):
    """A graph without static events: the _static mode has no patient column and the
    model then has no patient projection (equivalent to scaled_no_time)."""
    from pcgnn.config import FeatureConfig
    from pcgnn.model import NodeInput
    a = _arrays_from(tmp_path)
    assert a["patient"].shape[1] == 0 and a["patient_columns"] == []
    m = NodeInput(3, torch.zeros(3, dtype=torch.bool), ModelConfig(),
                  FeatureConfig(literal_mode="scaled_no_time_patient_static", include_text=False),
                  torch.Generator().manual_seed(0), 0)
    assert not hasattr(m, "patient_proj")


def _arrays_from(tmp_path):
    g = tmp_path / "nostatic"; g.mkdir()
    lines = []
    for e, s, v, t in [("0_1", 0, 5.0, "2110-01-01T00:00:00"), ("1_1", 1, 6.0, "2150-01-01T00:00:00")]:
        lines.append(f"<{D}event/{e}> <{O}hasSubject> <{D}subject/{s}> .")
        lines.append(f"<{D}event/{e}> <{O}hasCode> <{D}code/LAB_1> .")
        lines.append(f'<{D}event/{e}> <{O}time> "{t}"^^<{XSD}dateTime> .')
        lines.append(f'<{D}event/{e}> <{O}numericValue> "{v}"^^<{XSD}double> .')
    (g / "part-00000.nt").write_text("\n".join(lines) + "\n")
    return _patient_arrays(g, "scaled_no_time_patient_static")
