"""Check anonymous aggregate study data and the signed-rank calculations."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

if not __debug__:
    raise RuntimeError("Run without -O so the consistency checks are enabled.")
root, out = map(Path, sys.argv[1:])
p = root / "results/rq3"
out.mkdir(exist_ok=True, parents=True)
cnt = pd.read_csv(p / "item-counts.csv")
assert len(cnt) == 60
assert not cnt.duplicated(["task", "item", "source"]).any()
for (task, source), d in cnt.groupby(["task", "source"]):
    assert set(d["item"]) == set(range(1, 11))
    if task == 1:
        v = d[[f"count{i}" for i in range(1, 6)]].to_numpy()
        assert (v.sum(axis=1) == 8).all()
        assert np.array_equal(v @ np.arange(1, 6) / 8, d["mean"])
    else:
        assert np.all(d.votesA + d.votesB == 8)
        assert np.isclose(np.mean(abs(d.mean_A - d.mean_B)), {2: 2.57, 3: 1.164}[task])
        assert np.array_equal(np.where(d.mean_A > d.mean_B, "A", "B"), d.reference)
a, b = [
    cnt[cnt.source == s].set_index(["task", "item"]) for s in ("analysis", "survey")
]
diff = a[["count1", "count2", "count3", "count4", "count5", "votesA", "votesB"]].fillna(
    0
) - b[["count1", "count2", "count3", "count4", "count5", "votesA", "votesB"]].fillna(0)
assert (
    list(diff.index[(diff != 0).any(axis=1)]) == [(1, 10), (2, 1)]
    and abs(diff.values).sum() == 4
)
agreement = pd.read_csv(p / "agreement.csv")
for source, rows in agreement.groupby("source"):
    assert list(rows.sort_values("kappa").task) == [1, 3, 2]
    for task in [2, 3]:
        d = cnt[(cnt.task == task) & (cnt.source == source)]
        observed = 1 - (d.votesA * d.votesB / 28).mean()
        against_key = np.where(d.reference == "A", d.votesA, d.votesB).mean() / 8
        assert np.isclose(observed, rows.loc[rows.task == task, "observed"].iloc[0])
        assert np.isclose(
            against_key, rows.loc[rows.task == task, "ref_observed"].iloc[0]
        )
tests = pd.read_csv(p / "signed-rank.csv")


def recompute(row):
    n, w = row.nonzero, row.W
    if row.measure == "time":
        assert row.tie_term == 0 and n == 8
        sums = np.array(
            [
                sum((k + 1) * b for k, b in enumerate(mask))
                for mask in product([0, 1], repeat=n)
            ]
        )
        return min(1, 2 * np.mean(sums <= w))
    ev = n * (n + 1) / 4
    sd = np.sqrt((n * (n + 1) * (2 * n + 1) - row.tie_term / 2) / 24)
    return min(1, 2 * norm.sf((abs(w - ev) - 0.5) / sd))


tests["p_verified"] = [recompute(x) for x in tests.itertuples()]
assert np.allclose(tests.p_verified, tests.p, rtol=1e-9, atol=1e-12)


def holm(x):
    x = np.asarray(x)
    idx = x.argsort()
    return np.minimum(1, np.maximum.accumulate(x[idx] * np.arange(len(x), 0, -1)))[
        idx.argsort()
    ]


tests["p_holm_verified"] = tests.groupby(["measure", "source"]).p_verified.transform(
    holm
)
assert np.allclose(tests.p_holm, tests.p_holm_verified)
assert list(pd.read_csv(p / "time.csv").mean_seconds.round(2)) == [10.16, 9.60, 9.52]
tests.to_csv(out / "signed-rank-check.csv", index=False)
print(
    "Verified aggregate item counts, binary agreement rates and nine signed-rank p-values including sensitivity analyses."
)
print("Participant-level reconstruction requires the restricted study inputs.")
