"""Check archived results and regenerate manuscript summaries with no network access."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("verified-results"))
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "0") not in ("0", ""):
        raise SystemExit("Run with Python assertions enabled.")
    root = Path(__file__).resolve().parent
    out = args.out.resolve()
    for folder in ["results", "src", "scripts", "manifests"]:
        if out.is_relative_to(root / folder):
            raise SystemExit("Choose an output directory outside the input files.")
    for line in (root / "SHA256SUMS").read_text().splitlines():
        sha, f = line.split("  ", 1)
        if hashlib.sha256((root / f).read_bytes()).hexdigest() != sha:
            raise SystemExit(f"File checksum mismatch for {f}")
    out.mkdir(parents=True, exist_ok=True)
    for n in [1, 2, 3]:
        cmd = [sys.executable, "-B", root / f"scripts/check_rq{n}.py", root]
        if n == 2:
            cmd.append(root / "results/rq2/fits")
        cmd.append(out / f"rq{n}")
        subprocess.run(cmd, check=True)
    # Check the paper-facing summaries separately from the input digests.
    # Small differences in the last few digits are possible across platforms.
    for study in ("rq1", "rq2"):
        tables = sorted((root / "results" / study).glob("*.csv"))
        assert tables, f"Missing summary tables for {study}"
        for expected in tables:
            actual = out / study / expected.name
            pd.testing.assert_frame_equal(
                pd.read_csv(actual),
                pd.read_csv(expected),
                check_dtype=False,
                check_exact=False,
                atol=1e-10,
                rtol=1e-9,
                obj=expected.name,
            )
    print("All checks passed. Results written to", out)


if __name__ == "__main__":
    main()
