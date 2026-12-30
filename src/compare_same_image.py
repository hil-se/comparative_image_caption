"""Reproduce RQ2 on fixed same-image pairs using the archived and matched fits."""

import argparse
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=root / "results/rq2/fits")
    parser.add_argument("--out", type=Path, default=root / "verified-results/rq2")
    args = parser.parse_args()
    subprocess.run(
        [
            sys.executable,
            "-B",
            root / "scripts/check_rq2.py",
            root,
            args.fits,
            args.out,
        ],
        check=True,
    )
