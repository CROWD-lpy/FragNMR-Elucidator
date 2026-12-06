"""Evaluate a local FragNMR-Elucidator checkpoint on NC149 or matching peak and reference files."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def local_path(value):
    return Path(value).expanduser()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples
  python test.py --data-dir ncdata --checkpoint /path/to/last.pt --catalog ncdata/fragment_catalog.json
  python test.py --input /path/to/peaks.jsonl --truth /path/to/labels.csv --checkpoint /path/to/last.pt --catalog /path/to/catalog.pt

Open <out>/metrics/summary.csv for Hit@k and Tani@k at k = 1, 3, 5 and 10.""",
    )
    parser.add_argument(
        "--checkpoint", metavar="FILE", type=local_path, required=True,
        help="Local NMRexp checkpoint with a trained Rank head, e.g. last.pt.",
    )
    catalog_args = parser.add_mutually_exclusive_group(required=True)
    catalog_args.add_argument(
        "--catalog", "--fragments", metavar="FILE", type=local_path,
        help="Fragment catalog file matching the checkpoint. Use ncdata/fragment_catalog.json "
             "or the catalog.pt from training.",
    )
    catalog_args.add_argument(
        "--processed-dir", metavar="DIR", type=local_path,
        help="Alternative catalog argument. Read catalog.pt from this training data directory.",
    )
    parser.add_argument(
        "--data-dir", "--data", metavar="DIR", type=local_path, default=ROOT / "ncdata",
        help="Directory for inputs.jsonl, truth.csv and the optional inference_profiles.csv. "
             "Defaults to ncdata beside test.py. Explicit file arguments take precedence.",
    )
    parser.add_argument(
        "--input", metavar="FILE", type=local_path,
        help="Blinded peak lists and molecular formulas in JSONL. Default: <data-dir>/inputs.jsonl.",
    )
    parser.add_argument(
        "--truth", metavar="FILE", type=local_path,
        help="Reference CSV with sample_id and reference_smiles. Default: <data-dir>/truth.csv.",
    )
    parser.add_argument(
        "--device", metavar="DEVICE",
        help="Use cpu or a CUDA device such as cuda:0. The default is cuda:0 when available, else cpu.",
    )
    parser.add_argument(
        "--archive-cpu", action="store_true",
        help="Use per-compound CPU settings from <data-dir>/inference_profiles.csv or --profiles.",
    )
    parser.add_argument(
        "--profiles", metavar="FILE", type=local_path,
        help="Read per-compound CPU settings from this CSV. Implies --archive-cpu. "
             "Omit --device or use --device cpu.",
    )
    parser.add_argument(
        "--out", metavar="DIR", type=local_path, default=ROOT / "runs" / "nc149",
        help="Output directory, default runs/nc149 beside test.py. Reuse it to resume the same run.",
    )
    args = parser.parse_args()
    if (args.archive_cpu or args.profiles is not None) and args.device not in (None, "cpu"):
        parser.error("--archive-cpu and --profiles require CPU execution")

    catalog = args.catalog if args.catalog is not None else args.processed_dir / "catalog.pt"
    from fragnmr.evaluate import evaluate

    try:
        evaluate(
            args.checkpoint, catalog, args.data_dir, args.out,
            device=args.device, archive_cpu=args.archive_cpu,
            input_path=args.input, truth_path=args.truth, profiles_path=args.profiles,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
