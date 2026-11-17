
from __future__ import annotations

import argparse
from pathlib import Path

from config import DATA, ROOT_DIR
from utils.osm_reporting import aggregate_osm_oof


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True,
                        help="Experiment directory containing fold01/, fold02/, ...")
    parser.add_argument("--manifest", type=Path, default=DATA.fold_manifest_path)
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--fold-start", type=int, default=1)
    parser.add_argument("--fold-end", type=int, default=25)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    report = aggregate_osm_oof(
        args.runs_dir,
        manifest=args.manifest,
        root=args.root,
        fold_start=args.fold_start,
        fold_end=args.fold_end,
        output_dir=args.output_dir,
    )
    print(f"OSM OOF predictions: {report['oof_validation_images']}")
    print(f"Complete 25-fold development schedule: {report['complete_development_schedule']}")
    print(f"Report: {(args.output_dir or args.runs_dir / 'oof_reports') / 'oof_report.json'}")
    print("Held-out test partition was not loaded or evaluated.")


if __name__ == "__main__":
    main()
