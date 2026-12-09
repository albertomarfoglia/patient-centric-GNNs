"""Round-trip fidelity metrics of MEDS-RDF (Table 2): read a MEDS cohort, parse its N-Triples
export, rebuild the MEDS tables from the RDF and compare them with the originals.

The code below is cells 6 (MEDS reader), 8 (RDF reader and reconstruction) and 10 (fidelity
metrics and report) of the original analysis notebook, unchanged.
"""

MEDS_BASE_IRI = "https://teamheka.github.io/meds-ontology#"

# -------------------- notebook cell 6 --------------------
import json
from pathlib import Path
import polars as pl


def load_meds_events(meds_root: str) -> pl.DataFrame:
    """
    Read all .parquet files under <meds_root>/data/ recursively and
    return a single DataFrame with canonical MEDS event columns:
        subject_id, time, code, numeric_value, text_value
    Missing optional columns are added as null columns.
    """
    data_dir = Path(meds_root) / "data"
    files = sorted(data_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {data_dir}")

    # Cast to canonical types; add missing optional columns as nulls
    schema = {
        "subject_id": pl.Utf8,
        "time": pl.Datetime("us"),
        "code": pl.Utf8,
        "numeric_value": pl.Float64,
        "text_value": pl.Utf8,
    }

    df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")

    for col, dtype in schema.items():
        if col not in df.columns:
            df = df.with_columns(pl.lit(None).cast(dtype).alias(col))
        else:
            df = df.with_columns(pl.col(col).cast(dtype, strict=False))

    return df.select(list(schema.keys()))


def load_meds_codes(meds_root: str) -> pl.DataFrame | None:
    """Load codes.parquet from <meds_root>/metadata/ if it exists."""
    p1 = Path(meds_root) / "data"
    p2 = Path(meds_root) / "metadata" / "codes.parquet"

    codes = (
        pl.scan_parquet(f"{str(p1)}/**/*.parquet")
        .group_by("code")
        .n_unique()
        .select("code")
        .collect(engine="streaming")
    )

    if p2.exists():
        external_codes = (
            pl.read_parquet(p2)
            .select("parent_codes")
            .explode("parent_codes")
            .rename({"parent_codes": "code"})
        )

        codes = pl.concat([codes, external_codes]).unique()
    return codes


def load_meds_splits(meds_root: str) -> pl.DataFrame | None:
    """Load subject_splits.parquet from <meds_root>/metadata/ if it exists."""
    p = Path(meds_root) / "metadata" / "subject_splits.parquet"
    return pl.read_parquet(p) if p.exists() else None

# -------------------- notebook cell 8 --------------------
import gzip
import re
from collections import defaultdict


# ── N-Triples regex parsers ───────────────────────────────────────────────────

_NT_RE = re.compile(
    r"^"
    r"(<[^>]+>|_:\S+)"  # subject
    r"\s+(<[^>]+>)"  # predicate
    r'\s+(<[^>]+>|_:\S+|"(?:[^"\\]|\\.)*"(?:\^\^<[^>]+>|@[a-zA-Z-]+)?)'  # object
    r"\s*\.\s*$"
)
_LIT_RE = re.compile(
    r'^"((?:[^"\\]|\\.)*)"'
    r"(?:\^\^<([^>]+)>)?"
    r"(?:@([a-zA-Z-]+))?"
)


def _strip_iri(s: str) -> str:
    return s[1:-1] if s.startswith("<") and s.endswith(">") else s


def _parse_literal(raw: str) -> tuple[str | None, str | None]:
    """Return (lexical_value, datatype_iri) from a raw N-Triples object string."""
    m = _LIT_RE.match(raw)
    if not m:
        return None, None
    value = m.group(1).replace('\\"', '"').replace("\\\\", "\\").replace("\\n", "\n")
    return value, m.group(2)


def _cast_datetime(val: str | None):
    """Parse an ISO 8601 string to a Polars datetime scalar (microsecond precision)."""
    if val is None:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S%.f%Z", "%Y-%m-%dT%H:%M:%S"):
        try:
            return pl.Series([val]).str.to_datetime(
                format=fmt, strict=False, time_unit="us"
            )[0]
        except Exception:
            pass
    return None


def _iter_triples(path: Path):
    """Yield (subject, predicate, object) raw strings from one .nt or .nt.gz file."""
    opener = (
        gzip.open(path, "rt", encoding="utf-8")
        if path.suffix == ".gz"
        else open(path, encoding="utf-8")
    )
    with opener as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = _NT_RE.match(line)
            if m:
                yield m.group(1), m.group(2), m.group(3)


# ── Main RDF reconstruction functions ────────────────────────────────────────


def _build_rdf_index(rdf_root: str, meds_base_iri: str = MEDS_BASE_IRI) -> dict:
    """
    Stream all .nt / .nt.gz files under rdf_root and build a lightweight
    index: { node_iri: { predicate_iri: [object, ...] } }
    Also tracks which IRIs belong to each MEDS-OWL class.
    Returns a dict with keys: 'props', 'events', 'subjects', 'codes', 'splits', 'labels'.
    """
    B = meds_base_iri
    RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
    CLASS_MAP = {
        f"{B}Event": "events",
        f"{B}Subject": "subjects",
        f"{B}Code": "codes",
        f"{B}SubjectSplit": "splits",
        f"{B}SubjectLabel": "labels",
    }

    props = defaultdict(lambda: defaultdict(list))
    classes = {k: set() for k in ["events", "subjects", "codes", "splits", "labels"]}

    files = sorted(Path(rdf_root).rglob("*.nt")) + sorted(
        Path(rdf_root).rglob("*.nt.gz")
    )
    if not files:
        raise FileNotFoundError(f"No .nt / .nt.gz files found under {rdf_root}")

    for f in files:
        for s, p, o in _iter_triples(f):
            s, p = _strip_iri(s), _strip_iri(p)
            if p == RDF_TYPE:
                cls = _strip_iri(o)
                if cls in CLASS_MAP:
                    classes[CLASS_MAP[cls]].add(s)
            else:
                props[s][p].append(o)

    return {"props": props, **classes}


def _first_prop(props: dict, node: str, predicate: str) -> str | None:
    vals = props.get(node, {}).get(predicate, [])
    return vals[0] if vals else None


def reconstruct_events(index: dict, meds_base_iri: str = MEDS_BASE_IRI) -> pl.DataFrame:
    """
    Reconstruct the MEDS events DataFrame from the RDF index.
    Returns a DataFrame with columns: subject_id, time, code, numeric_value, text_value.
    """
    B = meds_base_iri
    props = index["props"]
    rows = []

    for ev in index["events"]:
        subj_iri = _strip_iri(_first_prop(props, ev, f"{B}hasSubject") or "")
        code_iri = _strip_iri(_first_prop(props, ev, f"{B}hasCode") or "")

        sid_raw = _first_prop(props, subj_iri, f"{B}subjectId")
        subject_id = _parse_literal(sid_raw)[0] if sid_raw else None

        # code string: prefer from Code node, fall back to codeString on Event
        cs_raw = _first_prop(props, code_iri, f"{B}codeString") or _first_prop(
            props, ev, f"{B}codeString"
        )
        code = _parse_literal(cs_raw)[0] if cs_raw else None

        time_raw, _ = _parse_literal(_first_prop(props, ev, f"{B}time") or "")
        num_raw, _ = _parse_literal(_first_prop(props, ev, f"{B}numericValue") or "")
        txt_raw, _ = _parse_literal(_first_prop(props, ev, f"{B}textValue") or "")

        rows.append(
            {
                "subject_id": subject_id,
                "time": _cast_datetime(time_raw),
                "code": code,
                "numeric_value": float(num_raw) if num_raw is not None else None,
                "text_value": txt_raw if txt_raw else None,
            }
        )

    schema = {
        "subject_id": pl.Utf8,
        "time": pl.Datetime("us"),
        "code": pl.Utf8,
        "numeric_value": pl.Float64,
        "text_value": pl.Utf8,
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)

    # if not rows:
    #     return pl.DataFrame(
    #         schema={
    #             "subject_id": pl.Utf8,
    #             "time": pl.Datetime("us"),
    #             "code": pl.Utf8,
    #             "numeric_value": pl.Float64,
    #             "text_value": pl.Utf8,
    #         }
    #     )
    # return pl.DataFrame(rows).with_columns(
    #     [
    #         pl.col("subject_id").cast(pl.Utf8),
    #         pl.col("code").cast(pl.Utf8),
    #         pl.col("numeric_value").cast(pl.Float64),
    #         pl.col("text_value").cast(pl.Utf8),
    #     ]
    # )


def reconstruct_codes(index: dict, meds_base_iri: str = MEDS_BASE_IRI) -> pl.DataFrame:
    """Reconstruct the MEDS code metadata DataFrame from the RDF index."""
    B = meds_base_iri
    props = index["props"]
    rows = []

    for code_iri in index["codes"]:
        cs_raw = _first_prop(props, code_iri, f"{B}codeString")
        desc_raw = _first_prop(props, code_iri, f"{B}codeDescription")
        rows.append(
            {
                "code": _parse_literal(cs_raw)[0] if cs_raw else None,
                "description": _parse_literal(desc_raw)[0] if desc_raw else None,
            }
        )

    if not rows:
        return pl.DataFrame(schema={"code": pl.Utf8, "description": pl.Utf8})
    return pl.DataFrame(rows)


def reconstruct_splits(index: dict, meds_base_iri: str = MEDS_BASE_IRI) -> pl.DataFrame:
    """Reconstruct the MEDS subject splits DataFrame from the RDF index."""
    B = meds_base_iri
    props = index["props"]
    rows = []

    for subj_iri in index["subjects"]:
        sid_raw = _first_prop(props, subj_iri, f"{B}subjectId")
        subject_id = _parse_literal(sid_raw)[0] if sid_raw else None
        split_iris = props.get(subj_iri, {}).get(f"{B}assignedSplit", [])
        for sp_iri in split_iris:
            sp_name = _strip_iri(sp_iri).rsplit("/", 1)[-1].rsplit("#", 1)[-1]
            rows.append({"subject_id": subject_id, "split": sp_name})

    if not rows:
        return pl.DataFrame(schema={"subject_id": pl.Utf8, "split": pl.Utf8})
    return pl.DataFrame(rows)

# -------------------- notebook cell 10 --------------------
import csv
from dataclasses import dataclass, field, asdict


@dataclass
class FidelityReport:
    dataset_name: str
    # structural
    n_events_original: int = 0
    n_events_reconstructed: int = 0
    structural_completeness: float = 0.0
    n_subjects_original: int = 0
    n_subjects_reconstructed: int = 0
    subject_completeness: float = 0.0
    # per-field exact match rates
    fidelity_subject_id: float = 0.0
    fidelity_code: float = 0.0
    fidelity_time: float = 0.0
    fidelity_numeric_value: float = 0.0
    fidelity_text_value: float = 0.0
    # null rates
    null_rate_orig_time: float = 0.0
    null_rate_orig_numeric_value: float = 0.0
    null_rate_orig_text_value: float = 0.0
    null_rate_recon_time: float = 0.0
    null_rate_recon_numeric_value: float = 0.0
    null_rate_recon_text_value: float = 0.0
    # numeric precision
    numeric_max_abs_error: float = 0.0
    numeric_mean_abs_error: float = 0.0
    numeric_relative_error_p99: float = 0.0
    # temporal precision
    time_exact_match_rate: float = 0.0
    time_max_delta_seconds: float = 0.0
    time_mean_delta_seconds: float = 0.0
    # codes
    n_codes_original: int = 0
    n_codes_reconstructed: int = 0
    code_completeness: float = 0.0
    # splits
    n_splits_original: int = 0
    n_splits_reconstructed: int = 0
    splits_exact_match: float = 0.0
    # known losses — always True by design, documented for the paper
    loss_subject_contiguity: bool = True  # RDF is unordered
    loss_null_semantics: bool = True  # absent triple ≠ explicit null
    loss_temporal_ordering: bool = True  # re-derived via sort
    notes: list = field(default_factory=list)

    def to_dict(self):
        d = asdict(self)
        d["notes"] = "; ".join(d["notes"])
        return d

    def summary(self) -> str:
        lines = [
            f"=== {self.dataset_name} ===",
            f"Events  : {self.n_events_reconstructed:,} / {self.n_events_original:,}  ({self.structural_completeness:.2%})",
            f"Subjects: {self.n_subjects_reconstructed:,} / {self.n_subjects_original:,}  ({self.subject_completeness:.2%})",
            f"Codes   : {self.n_codes_reconstructed:,} / {self.n_codes_original:,}  ({self.code_completeness:.2%})",
            "",
            "Field fidelity (exact-match rate on aligned rows):",
            f"  subject_id    {self.fidelity_subject_id:.4f}",
            f"  code          {self.fidelity_code:.4f}",
            f"  time          {self.fidelity_time:.4f}",
            f"  numeric_value {self.fidelity_numeric_value:.4f}",
            f"  text_value    {self.fidelity_text_value:.4f}",
            "",
            "Numeric precision:",
            f"  max |err|    {self.numeric_max_abs_error:.4g}",
            f"  mean |err|   {self.numeric_mean_abs_error:.4g}",
            f"  p99 rel err  {self.numeric_relative_error_p99:.4g}",
            "",
            "Temporal precision:",
            f"  exact match  {self.time_exact_match_rate:.4f}",
            f"  max Δ (s)    {self.time_max_delta_seconds:.3f}",
            f"  mean Δ (s)   {self.time_mean_delta_seconds:.3f}",
        ]
        if self.notes:
            lines += ["", "Notes:"] + [f"  - {n}" for n in self.notes]
        return "\n".join(lines)


# ── Low-level metric helpers ──────────────────────────────────────────────────


def _exact_match_rate(a: pl.Series, b: pl.Series) -> float:
    """Fraction of positions where a[i] == b[i]; null == null counts as a match."""
    if len(a) == 0:
        return 1.0
    both_null = a.is_null() & b.is_null()
    both_equal = (a == b).fill_null(False)
    return float((both_null | both_equal).mean())


def _numeric_fidelity(orig: pl.Series, recon: pl.Series):
    """Returns (exact_match_rate, max_abs_error, mean_abs_error, p99_rel_error)."""
    mask = orig.is_not_null() & recon.is_not_null()
    if mask.sum() == 0:
        return 1.0, 0.0, 0.0, 0.0
    o, r = orig.filter(mask), recon.filter(mask)
    diff = (o - r).abs()
    rel = diff / (o.abs().clip(lower_bound=1e-10))
    return (
        float((diff < 1e-9).mean() or 0.0),
        float(diff.max() or 0.0),
        float(diff.mean() or 0.0),
        float(rel.quantile(0.99) or 0.0),
    )


def _time_fidelity(orig: pl.Series, recon: pl.Series):
    """Returns (fidelity, exact_match_rate, max_delta_s, mean_delta_s)."""
    both_null = orig.is_null() & recon.is_null()
    both_not_null = orig.is_not_null() & recon.is_not_null()
    if both_not_null.sum() == 0:
        exact = float(both_null.mean())
        return exact, exact, 0.0, 0.0
    o, r = (
        orig.filter(both_not_null).cast(pl.Int64),
        recon.filter(both_not_null).cast(pl.Int64),
    )
    delta_us = (o - r).abs()
    delta_s = delta_us / 1_000_000
    fidelity = float((both_null | (orig == recon).fill_null(False)).mean() or 0.0)
    return (
        fidelity,
        float((delta_us == 0).mean() or 0.0),
        float(delta_s.max() or 0.0),
        float(delta_s.mean() or 0.0),
    )


# ── Main analysis function ────────────────────────────────────────────────────


def compute_fidelity(
    orig_events: pl.DataFrame,
    recon_events: pl.DataFrame,
    dataset_name: str,
    orig_codes: pl.DataFrame | None = None,
    recon_codes: pl.DataFrame | None = None,
    orig_splits: pl.DataFrame | None = None,
    recon_splits: pl.DataFrame | None = None,
) -> FidelityReport:
    """
    Compare original MEDS DataFrames against reconstructed ones.
    Rows are aligned by sorting on (subject_id, time, code).
    Returns a FidelityReport with all metrics populated.
    """
    r = FidelityReport(dataset_name=dataset_name)

    sort_cols = [c for c in ["subject_id", "time", "code"] if c in orig_events.columns]
    orig = orig_events.sort(sort_cols, nulls_last=True)
    recon = recon_events.sort(sort_cols, nulls_last=True)

    r.n_events_original = len(orig)
    r.n_events_reconstructed = len(recon)
    r.structural_completeness = (
        r.n_events_reconstructed / r.n_events_original if r.n_events_original else 0.0
    )
    r.n_subjects_original = orig["subject_id"].n_unique()
    r.n_subjects_reconstructed = recon["subject_id"].n_unique()
    r.subject_completeness = (
        r.n_subjects_reconstructed / r.n_subjects_original
        if r.n_subjects_original
        else 0.0
    )

    for col in ["time", "numeric_value", "text_value"]:
        if col in orig.columns:
            r.__dict__[f"null_rate_orig_{col}"] = float(
                orig[col].is_null().mean() or 0.0
            )
        if col in recon.columns:
            r.__dict__[f"null_rate_recon_{col}"] = float(
                recon[col].is_null().mean() or 0.0
            )

    # Align on the shorter side
    n = min(len(orig), len(recon))
    if n < len(orig):
        r.notes.append(f"Aligned on {n:,} rows (reconstructed has fewer events)")
    o, rc = orig.head(n), recon.head(n)

    if n > 0:
        r.fidelity_subject_id = _exact_match_rate(o["subject_id"], rc["subject_id"])
        r.fidelity_code = _exact_match_rate(o["code"], rc["code"])

        (
            r.fidelity_time,
            r.time_exact_match_rate,
            r.time_max_delta_seconds,
            r.time_mean_delta_seconds,
        ) = _time_fidelity(o["time"], rc["time"])

        (
            r.fidelity_numeric_value,
            r.numeric_max_abs_error,
            r.numeric_mean_abs_error,
            r.numeric_relative_error_p99,
        ) = _numeric_fidelity(o["numeric_value"], rc["numeric_value"])

        r.fidelity_text_value = _exact_match_rate(o["text_value"], rc["text_value"])

    # Codes
    if orig_codes is not None and len(orig_codes) > 0:
        r.n_codes_original = (
            orig_codes["code"].n_unique()
            if "code" in orig_codes.columns
            else len(orig_codes)
        )
        r.n_codes_reconstructed = (
            recon_codes["code"].n_unique()
            if recon_codes is not None and len(recon_codes) > 0
            else 0
        )
        r.code_completeness = (
            r.n_codes_reconstructed / r.n_codes_original if r.n_codes_original else 0.0
        )

    # Splits
    if (
        orig_splits is not None
        and len(orig_splits) > 0
        and recon_splits is not None
        and len(recon_splits) > 0
    ):
        orig_splits = orig_splits.with_columns(
            (pl.col("split") + "Split").alias("split")
        )
        print("ORIG SPLIT", orig_splits)
        print("RECON SPLI", recon_splits)
        r.n_splits_original = len(orig_splits)
        r.n_splits_reconstructed = len(recon_splits)
        orig_set = set(
            zip(orig_splits["subject_id"].to_list(), orig_splits["split"].to_list())
        )
        recon_set = set(
            zip(recon_splits["subject_id"].to_list(), recon_splits["split"].to_list())
        )
        r.splits_exact_match = (
            len(orig_set & recon_set) / len(orig_set) if orig_set else 0.0
        )

    return r


def compute_fidelity_with_join(
    orig_events: pl.DataFrame, recon_events: pl.DataFrame, name: str, **kwargs
) -> FidelityReport:
    """
    Fidelity analysis that handles duplicate (subject_id, time, code) keys
    by splitting into unique-key rows (joined) and duplicate-key rows (sorted alignment).
    """
    key = ["subject_id", "time", "code"]

    # ── Split into unique-key and duplicate-key rows ──────────────────────────
    orig_is_dup = pl.struct(key).is_duplicated()
    recon_is_dup = pl.struct(key).is_duplicated()

    orig_unique = orig_events.filter(~orig_is_dup)
    recon_unique = recon_events.filter(~recon_is_dup)

    orig_dup = orig_events.filter(orig_is_dup)
    recon_dup = recon_events.filter(recon_is_dup)

    print(
        f"  Unique-key rows  : {len(orig_unique):,} orig / {len(recon_unique):,} recon"
    )
    print(f"  Duplicate-key rows: {len(orig_dup):,} orig / {len(recon_dup):,} recon")

    # ── Unique rows: join on key, then compare value columns ──────────────────
    joined = orig_unique.join(
        recon_unique.rename(
            {"numeric_value": "numeric_value_r", "text_value": "text_value_r"}
        ),
        on=key,
        how="inner",
    )

    num_fidelity = _exact_match_rate(joined["numeric_value"], joined["numeric_value_r"])
    txt_fidelity = _exact_match_rate(joined["text_value"], joined["text_value_r"])

    _, num_max, num_mean, num_p99 = _numeric_fidelity(
        joined["numeric_value"], joined["numeric_value_r"]
    )

    print(f"\n  Unique-key rows — numeric_value fidelity : {num_fidelity:.4f}")
    print(f"  Unique-key rows — numeric max |err|      : {num_max:.4g}")
    print(f"  Unique-key rows — text_value fidelity    : {txt_fidelity:.4f}")

    # ── Duplicate rows: sort-align (best effort) ──────────────────────────────
    # For duplicates, position-based alignment after sort is the only option.
    # Results are reported separately and flagged as approximate.
    orig_dup_s = orig_dup.sort(key + ["numeric_value", "text_value"], nulls_last=True)
    recon_dup_s = recon_dup.sort(key + ["numeric_value", "text_value"], nulls_last=True)
    n = min(len(orig_dup_s), len(recon_dup_s))

    dup_num_fidelity = _exact_match_rate(
        orig_dup_s["numeric_value"].head(n), recon_dup_s["numeric_value"].head(n)
    )
    dup_txt_fidelity = _exact_match_rate(
        orig_dup_s["text_value"].head(n), recon_dup_s["text_value"].head(n)
    )

    print(
        f"\n  Duplicate-key rows — numeric_value fidelity (approx): {dup_num_fidelity:.4f}"
    )
    print(
        f"  Duplicate-key rows — text_value fidelity    (approx): {dup_txt_fidelity:.4f}"
    )
    print(
        f"  (alignment on duplicate rows is positional after extended sort — treat as lower bound)"
    )

    # ── Delegate the rest to the original compute_fidelity ────────────────────
    # Use the joined unique rows for the main report metrics
    orig_for_report = joined.select(key + ["numeric_value", "text_value"])
    recon_for_report = joined.select(
        [
            *key,
            pl.col("numeric_value_r").alias("numeric_value"),
            pl.col("text_value_r").alias("text_value"),
        ]
    )

    report = compute_fidelity(orig_for_report, recon_for_report, name, **kwargs)

    report.notes.append(
        f"{len(orig_dup):,} duplicate-key rows ({len(orig_dup) / len(orig_events):.1%} of events) "
        f"excluded from join-based metrics; reported separately above"
    )
    report.notes.append(
        f"Unique-key numeric_value fidelity: {num_fidelity:.4f}, max|err|: {num_max:.4g}"
    )
    report.notes.append(
        f"Duplicate-key numeric_value fidelity (approx): {dup_num_fidelity:.4f}"
    )

    return report


# Fields averaged across samples (mean ± std)
_FLOAT_FIELDS = [
    "structural_completeness",
    "subject_completeness",
    "fidelity_subject_id",
    "fidelity_code",
    "fidelity_time",
    "fidelity_numeric_value",
    "fidelity_text_value",
    "null_rate_orig_time",
    "null_rate_orig_numeric_value",
    "null_rate_orig_text_value",
    "null_rate_recon_time",
    "null_rate_recon_numeric_value",
    "null_rate_recon_text_value",
    "numeric_max_abs_error",
    "numeric_mean_abs_error",
    "numeric_relative_error_p99",
    "time_exact_match_rate",
    "time_max_delta_seconds",
    "time_mean_delta_seconds",
    "code_completeness",
    "splits_exact_match",
]
# Integer fields summed then averaged (reported as mean int)
_INT_FIELDS = [
    "n_events_original",
    "n_events_reconstructed",
    "n_subjects_original",
    "n_subjects_reconstructed",
    "n_codes_original",
    "n_codes_reconstructed",
    "n_splits_original",
    "n_splits_reconstructed",
]


def aggregate_reports(local_reports: list[FidelityReport]) -> FidelityReport:
    """
    Aggregate a list of FidelityReport objects (same dataset, different samples)
    into a single report whose float fields contain the mean across samples.
    Standard deviations are stored in report.notes as a JSON-serialisable dict
    so they are preserved in the CSV and can be used in LaTeX tables.
    """
    import statistics

    if not local_reports:
        raise ValueError("No reports to aggregate")
    if len(local_reports) == 1:
        return local_reports[0]

    name = local_reports[0].dataset_name
    agg = FidelityReport(dataset_name=name)

    # Float fields: mean (and std if n > 1)
    stds = {}
    for field in _FLOAT_FIELDS:
        values = [getattr(r, field) for r in local_reports]
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        setattr(agg, field, mean)
        stds[field] = std

    # Integer fields: round(mean)
    for field in _INT_FIELDS:
        values = [getattr(r, field) for r in local_reports]
        setattr(agg, field, round(statistics.mean(values)))

    # Bool fields: True only if all samples agree
    for field in [
        "loss_subject_contiguity",
        "loss_null_semantics",
        "loss_temporal_ordering",
    ]:
        setattr(agg, field, all(getattr(r, field) for r in local_reports))

    # Merge notes and append std summary
    all_notes = []
    for i, r in enumerate(local_reports):
        if r.notes:
            all_notes.append(f"[sample {i}] " + "; ".join(r.notes))
    agg.notes = all_notes
    agg.notes.append(
        f"Aggregated over {len(local_reports)} samples — "
        + ", ".join(f"{k}: ±{v:.4g}" for k, v in stds.items() if v > 0)
    )

    return agg


def stds_from_report(report: FidelityReport) -> dict[str, float]:
    """
    Extract per-field standard deviations from the notes of an aggregated report.
    Returns a dict {field: std} for fields that had non-zero std.
    """
    for note in report.notes:
        if note.startswith("Aggregated over"):
            # Parse "field: ±value" pairs
            result = {}
            parts = note.split(" — ", 1)
            if len(parts) == 2:
                for item in parts[1].split(", "):
                    if ": ±" in item:
                        k, v = item.split(": ±")
                        try:
                            result[k.strip()] = float(v)
                        except ValueError:
                            pass
            return result
    return {}
