"""SHACL validation versus the round-trip check (Supplement, Table S7).

Part A (real data): the MEDS-OWL v1.0.2 SHACL shapes (paper/shacl/meds-shapes_v1.0.2.ttl) are run on the
MIMIC-IV round-trip graph of sample 0 converted with meds2rdf v2.0.0, whose round trip shows a text_value
fidelity below 1 (literal sanitisation alters or drops some text values).
Part B (controlled faults): typical conversion errors are injected into the NEUROVASC round-trip graph of
sample 0 (fidelity 1.0). For each fault: does SHACL report a violation, and does the round-trip comparison
(event table reconstructed from the graph versus the unfaulted reconstruction) find a difference?

Inputs  data/round_trip/<DATASET>/rdf_<tag>/meds_100_0/*.nt and data/round_trip/results_<tag>/MIMIC__0.json
        (prep/round_trip/round_trip.py evaluate, meds2rdf v2.0.0 environment)
Outputs paper/output/shacl/{part_a_mimic.json, part_b_faults.json, part_b_faults.md}

    python paper/shacl_check.py A|B [--tag 2.0.0]       (pyshacl 0.40.2, rdflib)
"""
import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

from pyshacl import validate
from rdflib import XSD, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF

ROOT = Path(__file__).resolve().parents[1]
RT = Path(os.environ.get("ROUND_TRIP_DATA", ROOT / "data" / "round_trip")).resolve()
OUT = ROOT / "paper" / "output" / "shacl"
SHAPES = Graph().parse(ROOT / "paper" / "shacl" / "meds-shapes_v1.0.2.ttl")
M = Namespace("https://teamheka.github.io/meds-ontology#")
TAG = "2.0.0"


def shacl(g):
    t = time.time()
    conforms, rg, _ = validate(g, shacl_graph=SHAPES, inference="none", abort_on_first=False, allow_warnings=True)
    from pyshacl.rdfutil import stringify_node  # noqa: F401
    SH = Namespace("http://www.w3.org/ns/shacl#")
    res = list(rg.subjects(RDF.type, SH.ValidationResult))
    paths = Counter(str(rg.value(r, SH.resultPath)).split("#")[-1] for r in res)
    return bool(conforms), len(res), dict(paths), round(time.time() - t, 1)


def events(g):
    """Event table as the round trip reconstructs it: (subject id, code string, time, numeric value, text value)."""
    sid = {s: str(o) for s, o in g.subject_objects(M.subjectId)}
    rows = []
    for e in set(g.subjects(RDF.type, M.Event)):
        one = lambda p: (lambda v: None if v is None else (v.toPython() if isinstance(v, Literal) else str(v)))(g.value(e, p))
        rows.append((sid.get(g.value(e, M.hasSubject)), one(M.codeString), str(one(M.time)), one(M.numericValue), one(M.textValue)))
    return Counter(rows)


def part_a():
    f = RT / "MIMIC" / f"rdf_{TAG}" / "meds_100_0"
    g = Graph()
    for p in sorted(f.glob("*.nt")):
        g.parse(p, format="nt")
    rt = json.loads((RT / f"results_{TAG}" / "MIMIC__0.json").read_text())
    conforms, n, paths, sec = shacl(g)
    out = {"graph": f"MIMIC/rdf_{TAG}/meds_100_0", "triples": len(g),
           "events": len(set(g.subjects(RDF.type, M.Event))),
           "shacl_conforms": conforms, "shacl_violations": n, "violations_by_path": paths, "shacl_seconds": sec,
           "roundtrip_text_value_fidelity": rt["fidelity_text_value"],
           "roundtrip_text_null_rate_source_vs_graph": [rt["null_rate_orig_text_value"], rt["null_rate_recon_text_value"]]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "part_a_mimic.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def part_b():
    g0 = Graph()
    for p in sorted((RT / "NEUROVASC" / f"rdf_{TAG}" / "meds_100_0").glob("*.nt")):
        g0.parse(p, format="nt")
    ref = events(g0)
    rng = random.Random(0)
    ev = sorted(set(g0.subjects(RDF.type, M.Event)))
    num_ev = sorted(e for e in ev if g0.value(e, M.numericValue) is not None)
    time_ev = sorted(e for e in ev if g0.value(e, M.time) is not None)
    subs = sorted(set(g0.subjects(RDF.type, M.Subject)))
    pick = lambda xs: rng.sample(xs, 10)

    def copy():
        g = Graph(); g += g0; return g

    def f_value_changed(g):
        for e in pick(num_ev):
            v = g.value(e, M.numericValue); g.set((e, M.numericValue, Literal(float(v) + 1.0, datatype=XSD.double)))

    def f_code_string_altered(g):   # what literal sanitisation does to strings
        for e in pick(ev):
            v = str(g.value(e, M.codeString)); g.set((e, M.codeString, Literal(v.replace("/", "_", 1) + "_", datatype=XSD.string)))

    def f_time_shifted(g):
        import datetime as dt
        for e in pick(time_ev):
            v = g.value(e, M.time).toPython(); g.set((e, M.time, Literal(v + dt.timedelta(days=1), datatype=XSD.dateTime)))

    def f_wrong_subject(g):
        for e in pick(ev):
            s = g.value(e, M.hasSubject); g.remove((e, M.hasSubject, None))
            g.add((e, M.hasSubject, rng.choice([x for x in subs if x != s])))

    def f_events_dropped(g):
        for e in pick(ev):
            g.remove((e, None, None))

    def f_events_duplicated(g):
        for i, e in enumerate(pick(ev)):
            n = URIRef(str(e) + f"_dup{i}")
            for p, o in g0.predicate_objects(e):
                g.add((n, p, o))

    def f_value_dropped(g):    # what v2.0.0 does to some text values
        for e in pick(num_ev):
            g.remove((e, M.numericValue, None))

    def f_subject_link_missing(g):
        for e in pick(ev):
            g.remove((e, M.hasSubject, None))

    def f_wrong_datatype(g):
        for e in pick(num_ev):
            v = g.value(e, M.numericValue); g.set((e, M.numericValue, Literal(str(v), datatype=XSD.string)))

    def f_two_values(g):
        for e in pick(num_ev):
            v = g.value(e, M.numericValue); g.add((e, M.numericValue, Literal(float(v) * 2 + 1, datatype=XSD.double)))

    rows = []
    c, n, paths, sec = shacl(g0)
    rows.append(dict(fault="none (graph as converted)", shacl_detects=not c, shacl_violations=n, roundtrip_detects=False, roundtrip_rows_differing=0))
    for name, f in [(k, v) for k, v in locals().items() if k.startswith("f_")]:
        rng.seed(0)
        g = copy(); f(g)
        c, n, paths, sec = shacl(g)
        d = events(g); diff = sum(((d - ref) + (ref - d)).values())
        rows.append(dict(fault=name[2:], shacl_detects=not c, shacl_violations=n, violations_by_path=paths,
                         roundtrip_detects=diff > 0, roundtrip_rows_differing=diff))
        print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "part_b_faults.json").write_text(json.dumps(rows, indent=1))
    md = ["| Fault (10 events each) | SHACL (MEDS-OWL v1.0.2 shapes) | Round trip |", "|---|---|---|"]
    for r in rows:
        md.append(f"| {r['fault']} | {'violation' if r['shacl_detects'] else 'conforms'} ({r['shacl_violations']}) | "
                  f"{'difference' if r['roundtrip_detects'] else 'identical'} ({r['roundtrip_rows_differing']} rows) |")
    (OUT / "part_b_faults.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=["A", "B"])
    ap.add_argument("--tag", default=TAG, help="meds2rdf version tag of the round-trip graphs")
    a = ap.parse_args()
    TAG = a.tag
    {"A": part_a, "B": part_b}[a.part]()
