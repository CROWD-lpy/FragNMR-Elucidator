"""Run inference from blinded peak lists, then score the generated candidates."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rdkit
import torch
from filelock import FileLock, Timeout

from .chem import Catalog
from .metrics import read_truth, score_with_labels
from .model import Config, Model
from .peak_input import condition_for, read_blind
from .search import REFERENCE_SEARCH, generate


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_model(checkpoint, catalog_path, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("model_format") != "v6-cosine-ce-1":
        raise ValueError("Expected a FragNMR-Elucidator v6-cosine-ce-1 checkpoint.")
    train_args = state.get("train_args", {})
    if state.get("stage", train_args.get("stage")) != "nmrexp" or not state["model_config"].get("rank_weight"):
        raise ValueError("NC149 requires an NMRexp checkpoint trained with the Rank head.")
    catalog = Catalog(catalog_path)
    if catalog.tokenizer_sha256 != state["tokenizer_sha256"]:
        raise ValueError("Fragment vocabulary mismatch. Pass --catalog with the fragment catalog used for this checkpoint.")
    model = Model(catalog, Config(**state["model_config"])).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, bool(train_args.get("metadata", False))


def cpu_settings(path, sample_ids):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"sample_id", "mode", "threads"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected CSV columns sample_id, mode and threads")
        profiles = {}
        for row in reader:
            sid = row["sample_id"]
            mode, threads = row["mode"], int(row["threads"])
            if sid in profiles or mode not in {"native", "fast_cpu"} or threads < 1:
                raise ValueError(f"Invalid CPU profile for {sid}")
            profiles[sid] = mode, threads
    if set(profiles) != set(sample_ids):
        raise ValueError(f"{path}: CPU profiles must contain exactly one row for every input sample_id.")
    return profiles


def write_json(path, obj):
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def predict(checkpoint, catalog, rows, out, device, profiles, data_hashes):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    model, use_metadata = load_model(checkpoint, catalog, device)
    inputs = [condition_for(row, use_metadata) for row in rows]

    config = {
        "checkpoint_sha256": digest(checkpoint),
        "catalog_sha256": digest(catalog),
        **data_hashes,
        "code_sha256": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "torch": str(torch.__version__), "numpy": np.__version__, "rdkit": rdkit.__version__,
        "device": str(device), "n": len(rows), "metadata": use_metadata, "search": REFERENCE_SEARCH,
    }
    out.mkdir(exist_ok=True)
    manifest = out / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError(f"{out} contains a different evaluation. Choose another --out.")
    elif any(out.iterdir()):
        raise ValueError(f"{out} contains files from an unidentified evaluation. Choose another --out.")
    else:
        write_json(manifest, config)

    records = out / "records"
    records.mkdir(exist_ok=True)
    heads = {"native": (model.add_logits, model.candidate_add.forward)}
    if profiles is not None:
        from .fast_cpu import enable
        enable(model)
        heads["fast_cpu"] = model.add_logits, model.candidate_add.forward

    output = out / "predictions.jsonl.gz"
    temporary = out / "predictions.tmp.gz"
    try:
        with torch.inference_mode(), gzip.open(temporary, "wt", encoding="utf-8") as stream:
            for index, (row, condition) in enumerate(zip(rows, inputs), 1):
                sid = row["sample_id"]
                path = records / f"{index:03d}.json"
                if not path.exists():
                    if profiles is not None:
                        mode, threads = profiles[sid]
                        if torch.get_num_threads() != threads:
                            torch.set_num_threads(threads)
                        model.add_logits, model.candidate_add.forward = heads[mode]
                    start = perf_counter()
                    candidates = generate(model, condition, max_fragments=model.config.max_heavy, **REFERENCE_SEARCH)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    elapsed = perf_counter() - start
                    write_json(path, dict(sample_id=sid, formula_used=row["formula"], input=condition,
                                          seconds=elapsed, candidates=candidates))
                    print(f"{index}/{len(rows)}  {sid}  {len(candidates)} candidates  {elapsed:.1f} s", flush=True)
                line = path.read_text(encoding="utf-8")
                cached = json.loads(line)
                if (cached["sample_id"] != sid or cached["input"] != condition or
                        cached["formula_used"] != row["formula"] or not isinstance(cached["candidates"], list)):
                    raise ValueError(f"Incomplete or mismatched local prediction in {path}")
                stream.write(line)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def evaluate(checkpoint, catalog, data, out, device=None, archive_cpu=False, *,
             input_path=None, truth_path=None, profiles_path=None):
    input_path = input_path or data / "inputs.jsonl"
    truth_path = truth_path or data / "truth.csv"
    if archive_cpu and profiles_path is None:
        profiles_path = data / "inference_profiles.csv"
    for path in (checkpoint, catalog, input_path, truth_path, profiles_path):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

    if profiles_path is not None:
        if device is not None and torch.device(device).type != "cpu":
            raise ValueError("Per-compound CPU profiles require CPU execution.")
        device = "cpu"
    device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Run with --device cpu or use a CUDA-enabled PyTorch installation.")
    out.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(out / ".run.lock"), timeout=0):
            rows = read_blind(input_path)
            ids = {row["sample_id"] for row in rows}
            labels = read_truth(truth_path)
            if ids != labels.keys():
                missing = sorted(ids - labels.keys())
                extra = sorted(labels.keys() - ids)
                raise ValueError(f"Input and reference sample IDs differ. Missing from {truth_path}: "
                                 f"{missing[:5]}. Extra in {truth_path}: {extra[:5]}.")
            profiles = cpu_settings(profiles_path, ids) if profiles_path is not None else None
            data_hashes = {
                "input_sha256": digest(input_path),
                "truth_sha256": digest(truth_path),
                "profiles_sha256": digest(profiles_path) if profiles_path is not None else None,
            }
            predictions = predict(checkpoint, catalog, rows, out / "inference", device, profiles, data_hashes)
            score_with_labels(predictions, labels, out / "metrics")
    except Timeout as error:
        raise RuntimeError(f"Another evaluation is using {out}") from error
