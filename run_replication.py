"""Rebuild the analysis from a verified copy of the English Excel inputs."""
import argparse
import csv
from hashlib import file_digest
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CSV_OUTPUTS = ("estimates", "events", "cells", "placebo", "samples", "cohorts", "descriptives")


def verify_source(path):
    with (ROOT / "data_manifest.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            with (path / row["file"]).open("rb") as source_file:
                checksum = file_digest(source_file, "sha256").hexdigest()
            if checksum != row["sha256"]:
                raise ValueError(f"Workbook SHA-256 mismatch: {row['file']}")


def verify_outputs(output):
    import pandas as pd

    for name in CSV_OUTPUTS:
        filename = f"{name}.csv"
        rebuilt = pd.read_csv(output / filename)
        reference = pd.read_csv(ROOT / "results" / filename)
        pd.testing.assert_frame_equal(
            rebuilt, reference, check_dtype=False, check_exact=False, atol=1e-10, rtol=1e-8
        )


def run_script(name, *args):
    subprocess.run([sys.executable, str(ROOT / name), *(str(arg) for arg in args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "rebuilt")
    parser.add_argument("--check-source", action="store_true", help="Validate workbook files and exit.")
    args = parser.parse_args()
    try:
        verify_source(args.source)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Source validation failed: {exc}\n")
    print("Verified source data checksums.", flush=True)
    if args.check_source:
        return
    if args.output.resolve().is_relative_to((ROOT / "results").resolve()):
        parser.error("--output must be separate from the bundled reference results.")
    run_script("analyze.py", args.source, args.output, "--verify", ROOT / "results" / "estimates.json")
    verify_outputs(args.output)
    run_script("figures.py", args.output, args.output / "figures")
    print(f"Verified all {len(CSV_OUTPUTS)} regenerated result tables and rendered three figures.")


if __name__ == "__main__":
    main()
