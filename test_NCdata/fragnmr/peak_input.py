"""Parse the blinded peak lists with the released FragNMR input conventions."""
import json
import math
import re

FIELDS = {"sample_id", "formula", "h_peaks", "c_peaks", "h_mhz", "c_mhz", "h_solvent", "c_solvent"}
PEAK_FIELDS = {"ppm", "lo", "hi", "integral", "mult", "j"}
FORMULA = re.compile(r"(?:[A-Z][a-z]?(?:[1-9][0-9]*)?)+")

def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated JSON key {key!r}")
        result[key] = value
    return result


def read_blind(path):
    with path.open(encoding="utf-8-sig") as f:
        records = []
        ids = set()
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line, object_pairs_hook=unique_object)
            if not isinstance(row, dict) or row.keys() - FIELDS:
                raise ValueError(f"{path}:{n}: expected only blind input fields {sorted(FIELDS)}")
            key = row.get("sample_id")
            if not isinstance(key, str) or not key.strip() or key != key.strip() or key in ids:
                raise ValueError(f"{path}:{n}: invalid or duplicate sample_id {key!r}")
            ids.add(key)
            records.append(row)
    if not records:
        raise ValueError(f"No inputs in {path}")
    return records


def numeric(value):
    return type(value) in (float, int) and math.isfinite(value)


def condition_for(row, metadata=False):
    from .chem import formula_vector
    from .data import condition
    from .data_io import parse_peaks

    key = row["sample_id"]
    selected = dict(row)
    for k in "hc":
        values = row.get(k + "_peaks", [])
        if not isinstance(values, list):
            raise ValueError(f"{key}: expected {k}_peaks array")
        for i, peak in enumerate(values):
            if not isinstance(peak, dict) or peak.keys() - PEAK_FIELDS or not numeric(peak.get("ppm")):
                raise ValueError(f"{key}: invalid {k}_peaks[{i}]")
            for field in ("lo", "hi", "integral"):
                if peak.get(field) is not None and not numeric(peak[field]):
                    raise ValueError(f"{key}: invalid {k}_peaks[{i}].{field}")
            if (peak.get("lo") is None) != (peak.get("hi") is None):
                raise ValueError(f"{key}: range requires two endpoints")
            js = peak.get("j")
            if js is not None and (not isinstance(js, list) or not all(numeric(v) for v in js)):
                raise ValueError(f"{key}: invalid coupling constants at {k}_peaks[{i}]")
            if peak.get("mult") is not None and not isinstance(peak["mult"], str):
                raise ValueError(f"{key}: invalid multiplicity at {k}_peaks[{i}]")
        selected[k + "_peaks"] = parse_peaks(values, k.upper())
        if not values:
            raise ValueError(f"{key}: full-condition test requires {k}_peaks")
        mhz = row.get(k + "_mhz")
        solvent = row.get(k + "_solvent")
        if mhz is not None and (not numeric(mhz) or mhz <= 0):
            raise ValueError(f"{key}: invalid {k}_mhz")
        if solvent is not None and not isinstance(solvent, str):
            raise ValueError(f"{key}: invalid {k}_solvent")
    f = row.get("formula")
    if not isinstance(f, str) or not FORMULA.fullmatch(f):
        raise ValueError(f"{key}: formula must be a neutral molecular formula")
    selected["formula_counts"] = formula_vector(f).tolist()
    return condition(selected, mode="hc", formula=True, annotations="full", metadata=metadata)
