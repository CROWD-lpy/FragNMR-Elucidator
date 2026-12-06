"""Score complete final candidate pools using FragNMR's planar identity and Morgan fingerprints."""
import csv
from functools import lru_cache
import gzip
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

KS = (1, 3, 5, 10)
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False, useBondTypes=True)
SCORES = ("score", "prior", "match", "prior_z", "match_z", "add_logp", "connect_logp", "n_fragments", "n_connections")


@lru_cache(maxsize=32768)
def planar(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def read_truth(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        labels = {}
        reader = csv.DictReader(f)
        if not {"sample_id", "reference_smiles"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected CSV columns sample_id and reference_smiles")
        for row in reader:
            sid = row["sample_id"]
            if not sid or sid in labels or planar(row["reference_smiles"]) is None:
                raise ValueError(f"Missing/duplicate ID or invalid reference for {sid!r}")
            labels[sid] = row["reference_smiles"]
    if not labels:
        raise ValueError("Label file is empty")
    return labels


def fingerprint(smiles):
    return FINGERPRINT.GetFingerprint(Chem.MolFromSmiles(smiles))


def score_one(sid, target, candidates):
    ref = planar(target)
    if not isinstance(candidates, list):
        raise ValueError(f"{sid}: candidates must be a list (empty is valid)")
    final = {}
    for c in candidates:
        key = planar(c["smiles"])
        if not math.isfinite(c["prior"]) or not math.isfinite(c["score"]):
            raise ValueError(f"{sid}: non-finite prior or final score")
        if key:
            final.setdefault(key, c)
    valid = list(final)
    prior_sorted = sorted(candidates, key=lambda c: (-c["prior"], c["smiles"]))
    pre = dict.fromkeys(s for c in prior_sorted if (s := planar(c["smiles"])) is not None)
    rank = valid.index(ref) + 1 if ref in final else None
    before = list(pre).index(ref) + 1 if ref in pre else None
    fp = fingerprint(ref)
    values = DataStructs.BulkTanimotoSimilarity(fp, [fingerprint(s) for s in valid[:10]])
    row = dict(sample_id=sid, reference_smiles=target, reference_2d=ref, top1_2d=next(iter(valid), ""),
               n_raw=len(candidates), pool_size=len(valid), rank_before=before, rank_final=rank,
               status="in_pool" if rank else ("absent_from_pool" if final else "empty_pool"))
    for k in KS:
        row[f"Hit@{k}"] = int(rank is not None and rank <= k)
        row[f"Tani@{k}"] = max(values[:k], default=0.0)
    top = [dict(sample_id=sid, rank=i, smiles=final[s]["smiles"], smiles_2d=s,
                exact_2d=int(s == ref), tanimoto=values[i-1], **{field: final[s].get(field) for field in SCORES})
           for i, s in enumerate(valid[:10], 1)]
    return row, top


def write_rows(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def score_predictions(predictions, truth, out):
    return score_with_labels(predictions, read_truth(truth), out)


def score_with_labels(predictions, labels, out):
    results = {}
    top = {}
    opener = gzip.open if predictions.suffix == ".gz" else open
    with opener(predictions, mode="rt", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            sid = record["sample_id"]
            if sid in results or sid not in labels:
                raise ValueError(f"Duplicate prediction or missing truth for {sid}")
            results[sid], top[sid] = score_one(sid, labels[sid], record["candidates"])
    if set(labels) != set(results):
        raise ValueError(f"Missing predictions for {sorted(set(labels)-set(results))[:12]}")
    rows = [results[sid] for sid in labels]
    n = len(rows)
    in_pool = sum(r["rank_final"] is not None for r in rows)
    summary = dict(n=n, empty_pool=sum(r["pool_size"] == 0 for r in rows), in_pool=in_pool, oracle_pool=in_pool/n)
    for k in KS:
        hits = sum(r[f"Hit@{k}"] for r in rows)
        summary[f"hits@{k}"] = hits
        summary[f"Hit@{k}"] = hits/n
        summary[f"Tani@{k}"] = sum(r[f"Tani@{k}"] for r in rows)/n
    out.parent.mkdir(parents=True, exist_ok=True)
    # Stage all files before the atomic rename. Repeating a score command has no effect on prior results.
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "metrics"
        stage.mkdir()
        write_rows(stage / "summary.csv", summary, [summary])
        write_rows(stage / "cases.csv", rows[0], rows)
        write_rows(stage / "top10.csv", ["sample_id", "rank", "smiles", "smiles_2d", "exact_2d", "tanimoto", *SCORES],
                   (candidate for sid in labels for candidate in top[sid]))
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if out.exists():
            if (not out.is_dir() or {f.name for f in stage.iterdir()} != {f.name for f in out.iterdir()}
                    or any(f.read_bytes() != (out / f.name).read_bytes() for f in stage.iterdir())):
                raise ValueError(f"{out} already exists with other contents; choose a different --out")
        else:
            os.rename(stage, out)
    print(json.dumps(summary, indent=2))
