"""Audit the archived runs against the official manifests. No GPU, network or training needed."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

if not __debug__:
    raise RuntimeError("Run without -O so the consistency checks are enabled.")
root, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root / "src"))
from run_extension_experiments import (
    comparison_count,
    SplitData,
    generate_general_pairs,
    generate_same_image_pairs,
)

grid = [v / 10 for v in range(1, 10)] + [1.0, 2.0, 3.0, 4.0, 5.0]
keys = ["dataset", "representation", "objective", "pair_condition", "N", "seed"]
numeric = [
    "pearson",
    "spearman",
    "kendall_c",
    "general_pair_accuracy",
    "same_image_accuracy",
]
seeds = list(range(10))


def holm(values):
    p = np.array(values, dtype=float)
    order = p.argsort()
    return np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))[
        order.argsort()
    ]


def verify_pairs(pairs, data, q, same):
    a, b = pairs.first.ravel(), pairs.second.ravel()
    assert len(a) == len(b) == len(pairs.labels) == q
    assert np.all((a != b) & ((data.images[a] == data.images[b]) == same))
    assert (pairs.labels != 0).all()
    assert np.array_equal(pairs.labels, np.sign(data.ratings[a] - data.ratings[b]))
    assert len(np.unique(np.minimum(a, b) * len(data) + np.maximum(a, b))) == q
    return np.bincount(np.concatenate([a, b]), minlength=len(data))


records = []
for file in sorted((root / "results/extensions/controlled").glob("*.csv")):
    meta = json.loads(file.with_suffix(".metadata.json").read_text())
    assert hashlib.sha256(file.read_bytes()).hexdigest() == meta["result_sha256"]
    data = pd.read_csv(file)
    for field in ["dataset", "representation", "embedding_tag", "rating_mode"]:
        assert set(data[field]) == {meta[field]}
    assert list(meta["seeds"]) == seeds and set(data.seed) == set(seeds)
    assert set(data.objective) == set(meta["objectives"])
    assert set(data.N.dropna()) == set(meta["n_values"])
    assert set(data.rating_mode) == {"rounded_mean"}
    assert np.isfinite(data[numeric]).all().all()
    assert (data.epochs_trained.between(1, 500)).all()
    assert (
        meta["epochs"],
        meta["batch_size"],
        meta["patience"],
        meta["learning_rate"],
        meta["margin"],
    ) == (500, 256, 15, 0.001, 1)
    records.append(data)
df = pd.concat(records, ignore_index=True)
assert len(records) == 6 and len(df) == 880 and not df.duplicated(keys).any()
assert set(df.representation) == {"vilbert", "clip-vit-b32"}
assert set(df.dataset) == {"VICR", "FlickrExpert"}
assert set(df.pair_condition) == {"individual_ratings", "different_image", "same_image"}
assert (df.groupby(keys[:-1], dropna=False).size() == 10).all()
summary = df.groupby(keys[:-1], dropna=False)[numeric].agg(["mean", "std"])
summary.columns = ["_".join(c) for c in summary.columns]
summary.reset_index().to_csv(out / "summaries.csv", index=False)
audits = []
counts = []
coverage = []
tests = []
crossings = []
for dataset, key, expected in [
    ("FlickrExpert", "flickr_expert", (3693, 810, 1161)),
    ("VICR", "vicr", (10175, 2310, 3161)),
]:
    manifest = pd.read_csv(root / "manifests" / (key + "_official.csv"))
    assert np.array_equal(
        np.round(manifest.mean_rating.to_numpy(dtype=np.float32)),
        manifest.rounded_rating,
    )
    assert manifest.record_id.is_unique
    splits = {}
    same = {}
    for name, n in zip(["train", "val", "test"], expected):
        part = manifest[manifest.split == name]
        assert len(part) == n and np.array_equal(part.split_index, np.arange(n))
        splits[name] = s = SplitData(
            np.arange(n)[:, None],
            part.rounded_rating.to_numpy(),
            part.image_name.to_numpy(),
        )
        size = part.groupby("image_id").size()
        tied = part.groupby(["image_id", "rounded_rating"]).size()
        total = int((size * (size - 1) // 2).sum())
        skip = int((tied * (tied - 1) // 2).sum())
        same[name] = total - skip
        z = generate_same_image_pairs(s)
        verify_pairs(z, s, same[name], True)
        assert np.all(z.first < z.second)
        audits.append(
            dict(
                dataset=dataset,
                split=name,
                items=n,
                ratings=part.rating_count.sum(),
                images=len(size),
                multiple=int((size > 1).sum()),
                with_comparison=len(set(s.images[z.first.ravel()])),
                possible_same=total,
                ties=skip,
                eligible_same=same[name],
            )
        )
    for id_col in ["image_id", "image_name"]:
        assert manifest.groupby(id_col).split.nunique().max() == 1
    archived = df[df.dataset == dataset]
    assert (archived.test_examples == expected[2]).all()
    assert (archived.general_test_pairs == min(5 * expected[2], 20000)).all()
    assert (archived.same_image_test_pairs == same["test"]).all()
    same_rows = archived[archived.pair_condition == "same_image"]
    assert (same_rows.train_pairs == same["train"]).all() and (
        same_rows.val_pairs == same["val"]
    ).all()
    individual = archived[archived.pair_condition == "individual_ratings"]
    assert (individual.objective == "regression").all()
    assert (individual.train_pairs == 0).all() and (
        individual.train_examples == expected[0]
    ).all()
    general = archived[archived.pair_condition == "different_image"]
    for budget in grid:
        rows = general[general.N == budget]
        assert len(rows) == (20 if budget < 1 else 40)
        result = dict(dataset=dataset, N=budget)
        for part, offset in [("train", 0), ("val", 1_000_000)]:
            n = len(splits[part])
            count = comparison_count(n, budget)
            assert count == max(1, round(n * budget))
            assert (rows[part + "_pairs"] == count).all()
            if budget == 1:
                assert count == n
            result[part] = count
            if budget == 1:
                for seed in seeds:
                    pairs = generate_general_pairs(splits[part], count, seed + offset)
                    deg = verify_pairs(pairs, splits[part], count, False)
                    assert np.sum(deg) == 2 * n
                    coverage.append(
                        dict(
                            dataset=dataset,
                            split=part,
                            seed=seed,
                            items=n,
                            pairs=count,
                            zero=int(sum(deg == 0)),
                            once=int(sum(deg == 1)),
                            multiple=int(sum(deg > 1)),
                            mean_degree=deg.mean(),
                        )
                    )
        counts.append(result)
    focus = archived[archived.representation == "vilbert"]
    d = focus[(focus.N == 1) | (focus.objective == "regression")]
    for metric in numeric[:3]:
        reg, h, bt = [
            d[d.objective == model].sort_values("seed")[metric].to_numpy()
            for model in ["regression", "hinge", "bradley_terry"]
        ]
        assert len(reg) == len(h) == len(bt) == 10
        for label, comp in [("hinge", h), ("BT", bt)]:
            for family, fn in [
                ("Welch", lambda x, y: stats.ttest_ind(x, y, equal_var=False)),
                ("paired", stats.ttest_rel),
            ]:
                res = fn(reg, comp)
                tests.append(
                    dict(
                        family=family,
                        dataset=dataset,
                        metric=metric,
                        contrast="reg-" + label,
                        difference=reg.mean() - comp.mean(),
                        statistic=res.statistic,
                        p=res.pvalue,
                    )
                )
        assert len(np.unique(np.abs(bt - h))) == 10 and not np.any(bt == h)
        res = stats.wilcoxon(bt, h, method="exact")
        tests.append(
            dict(
                family="signed-rank",
                dataset=dataset,
                metric=metric,
                contrast="BT-hinge",
                difference=bt.mean() - h.mean(),
                statistic=res.statistic,
                p=res.pvalue,
            )
        )
    for obj in ["hinge", "bradley_terry"]:
        sweep = (
            focus[
                (focus.objective == obj) & (focus.pair_condition == "different_image")
            ]
            .groupby("N")[numeric[:3]]
            .mean()
        )
        reg = focus[focus.objective == "regression"][numeric[:3]].mean()
        assert list(sweep.index) == grid and (sweep.pearson < reg.pearson).all()
        both = sweep.index[
            (sweep.spearman > reg.spearman) & (sweep.kendall_c > reg.kendall_c)
        ]
        gain = (sweep.loc[0.5] - sweep.loc[0.1]) / (sweep.max() - sweep.loc[0.1])
        crossings.append(
            dict(
                dataset=dataset,
                loss=obj,
                first_above=both.min() if len(both) else None,
                gain_spearman=gain.spearman,
                gain_kendall_c=gain.kendall_c,
            )
        )
tests = pd.DataFrame(tests)
tests["p_holm"] = tests.groupby("family").p.transform(holm)
for name, rows in [
    ("split-counts", audits),
    ("budgets", counts),
    ("coverage-at-one", coverage),
    ("tests", tests),
    ("sweep", crossings),
]:
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
print(
    "Checked 880 rows and 14 ViLBERT budgets per dataset. All 40 ViLBERT N=1 fits have m=n."
)
print(
    "Reconstructed the N=1 training and validation pairs for each of the ten seeds and both datasets."
)
left, right = [
    pd.read_csv(root / "manifests" / f"{name}_official.csv")[
        ["image_id", "split"]
    ].drop_duplicates()
    for name in ["flickr_expert", "vicr"]
]
shared = left.merge(right, on="image_id", validate="one_to_one")
assert len(shared) == 1000 and (shared.split_x == shared.split_y).all()
assert shared.groupby("split_x").size().to_dict() == {
    "train": 650,
    "val": 150,
    "test": 200,
}
print(
    "Verified 1,000 common image IDs, including 200 shared test images. All split assignments agree."
)
