"""Train the paper's ViLBERT RQ1 models with the official split boundaries.

Defaults to VICR. Pass --dataset flickr_expert for the other dataset.
Use --help for the controlled runner's full argument list.
"""

import sys
from pathlib import Path

from run_extension_experiments import main


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    supplied = sys.argv[1:]
    # The runner permits an explicit command-line value to override each default.
    sys.argv[1:] = [
        "--dataset",
        "vicr",
        "--representation",
        "vilbert",
        "--embedding-tag",
        "vilbert",
        "--objectives",
        "hinge,bradley_terry",
        "--n-values",
        "1",
        "--skip-same-image-models",
        "--output",
        str(root / "new-runs" / "rq1-comparisons.csv"),
        *supplied,
    ]
    main()
