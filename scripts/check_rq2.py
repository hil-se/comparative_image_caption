"""Recompute RQ2 from the archived controlled runs, official manifests and 40 new fits.

Usage: python scripts/check_rq2.py . results/rq2/fits output_dir
"""

import csv
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

if not __debug__:
    raise RuntimeError("Run without -O so the consistency checks are enabled.")
repo, fits, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(repo / "src"))
from run_extension_experiments import (
    SplitData,
    generate_general_pairs,
    generate_same_image_pairs,
)

models = ("regression", "different_hinge", "different_bt", "same_hinge", "same_bt")
seeds, summary, tests, audit = [], [], [], []
assert len(list(fits.glob("*.npz"))) == 40


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def add_score(dataset, model, seed, train, val, test, correct, source):
    seeds.append(
        dict(
            dataset=dataset,
            model=model,
            seed=seed,
            train_pairs=train,
            val_pairs=val,
            correct=correct,
            test_pairs=test,
            accuracy=correct / test,
            source=source,
        )
    )


for key, label, ntrain, nval, ntest in [
    ("flickr_expert", "Flickr-Expert", 4723, 989, 1488),
    ("vicr", "VICR", 5066, 1073, 1701),
]:
    baseline = (
        repo
        / "results/extensions/controlled"
        / (key.replace("_", "-") + "-vilbert.csv")
    )
    meta = json.loads(baseline.with_suffix(".metadata.json").read_text())
    assert hashlib.sha256(baseline.read_bytes()).hexdigest() == meta["result_sha256"]
    for row in read_csv(baseline):
        condition = row["pair_condition"]
        if condition == "different_image":
            continue
        model = (
            "regression"
            if condition == "individual_ratings"
            else {"hinge": "same_hinge", "bradley_terry": "same_bt"}[row["objective"]]
        )
        assert (
            int(row["same_image_test_pairs"]) == ntest
            and row["rating_mode"] == "rounded_mean"
        )
        tr, va = int(row["train_pairs"]), int(row["val_pairs"])
        assert (tr, va) == ((0, 0) if model == "regression" else (ntrain, nval))
        accuracy = float(row["same_image_accuracy"])
        correct = round(accuracy * ntest)
        assert abs(accuracy - correct / ntest) < 1e-14
        add_score(label, model, int(row["seed"]), tr, va, ntest, correct, "archived")
    manifest = read_csv(repo / "manifests" / (key + "_official.csv"))
    indexed, ids = {}, {}
    for name in ("train", "val", "test"):
        rows = [r for r in manifest if r["split"] == name]
        ix = np.arange(len(rows))
        assert np.array_equal(ix, [int(r["split_index"]) for r in rows])
        indexed[name] = SplitData(
            ix[:, None],
            np.array([int(r["rounded_rating"]) for r in rows]),
            np.array([r["image_name"] for r in rows]),
        )
        ids[name] = {r["image_id"] for r in rows}
    for a, b in combinations(indexed, 2):
        id_overlap = len(ids[a] & ids[b])
        name_overlap = len(set(indexed[a].images) & set(indexed[b].images))
        assert id_overlap == name_overlap == 0
        audit.append(
            dict(
                dataset=label,
                first=a,
                second=b,
                common_image_ids=id_overlap,
                common_image_filenames=name_overlap,
            )
        )
    for seed in range(10):
        expected_pairs = {
            "train": generate_general_pairs(indexed["train"], ntrain, seed),
            "val": generate_general_pairs(indexed["val"], nval, seed + 1_000_000),
            "test": generate_same_image_pairs(indexed["test"]),
        }
        for obj, model in (
            ("hinge", "different_hinge"),
            ("bradley_terry", "different_bt"),
        ):
            with np.load(fits / f"{key}-{seed}-{obj}.npz") as run:
                info = json.loads(run["info"].item())
                assert (info["dataset"], info["seed"], info["objective"]) == (
                    key,
                    seed,
                    obj,
                )
                assert (
                    info["hashes"] == meta["source_sha256"]
                    and info["tensorflow"] == meta["tensorflow_version"]
                )
                for name, pairs in expected_pairs.items():
                    expected = np.column_stack(
                        (pairs.first, pairs.second, pairs.labels)
                    )
                    assert np.array_equal(expected, run[name])
                    assert (
                        hashlib.sha256(run[name].tobytes()).hexdigest()
                        == info["pair_hashes"][name]
                    )
                assert len(run["test"]) == ntest
                assert all(
                    np.isfinite(run[name]).all()
                    for name in ["first", "second", "loss", "val_loss"]
                )
                correct = int(
                    np.sum(
                        np.where(run["first"] > run["second"], 1, -1)
                        == run["test"][:, 2]
                    )
                )
                assert info["correct"] == correct
                add_score(
                    label, model, seed, ntrain, nval, ntest, correct, "matched rerun"
                )
    scores = {}
    for model in models:
        entries = sorted(
            (r for r in seeds if r["model"] == model and r["dataset"] == label),
            key=lambda r: r["seed"],
        )
        assert [r["seed"] for r in entries] == list(range(10))
        scores[model] = np.array([r["accuracy"] for r in entries])
        summary.append(
            dict(
                dataset=label,
                model=model,
                mean=scores[model].mean(),
                sd=scores[model].std(ddof=1),
            )
        )
    for second, first in combinations(models, 2):
        difference = scores[first] - scores[second]
        t, p = stats.ttest_rel(scores[first], scores[second])
        assert np.isclose(t, difference.mean() / (difference.std(ddof=1) / np.sqrt(10)))
        assert np.isclose(p, 2 * stats.t.sf(abs(t), 9))
        tests.append(
            dict(
                dataset=label,
                first=first,
                second=second,
                difference=difference.mean(),
                t=t,
                df=9,
                p_raw=p,
            )
        )

assert len(seeds) == 100 and len(tests) == 20
pvalues = np.array([row["p_raw"] for row in tests])
order = np.argsort(pvalues)
for i, corrected in zip(
    order, np.maximum.accumulate(pvalues[order] * np.arange(20, 0, -1)).clip(0, 1)
):
    tests[i]["p_holm"] = corrected
for name, rows in (
    ("matched-seeds", seeds),
    ("accuracy", summary),
    ("holm-tests", tests),
    ("split-audit", audit),
):
    with (out / (name + ".csv")).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
assert len([r for r in tests if r["p_holm"] < 0.05]) == 0
assert np.isclose(min(r["p_holm"] for r in tests), 0.0543084380160948)
print(
    "Verified 40 matched fits, 100 seed accuracies and 20 Holm-adjusted paired tests."
)
