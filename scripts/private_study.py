"""Optional private analysis. Run with the study directory and a separate output directory."""

import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

p = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
survey = (
    pd.read_csv(
        p / "results" / "Qualtrics_HumanEval_Results_Timing_vFinal.csv", skiprows=[1, 2]
    )
    .dropna(subset=["Finished"])
    .reset_index(drop=True)
)
assert len(survey) == 8
book = p / "results" / "Image-caption_GT_ VS_Human_Rating.xlsx"
sheets = [pd.read_excel(book, sheet_name=i, nrows=10) for i in [3, 6, 7]]
record = pd.read_csv(p / "data/Image-caption-rating.csv")
codes = record["Ground_Truth"].values
raw = [
    survey[[f"Task {j}_{k:02d}" for k in range(1, 11)]].to_numpy() for j in range(1, 4)
]
raw[0] = np.array([[int(i[0]) for i in row] for row in raw[0]])
wb = [
    x.iloc[:, 2:10].values.T.astype(int) if i == 0 else x.iloc[:, 3:11].values.T
    for i, x in enumerate(sheets)
]
assert np.array_equal(wb[0], record.iloc[:, 2:10].values.T)
for j in range(3):
    assert raw[j].shape == wb[j].shape == (8, 10)
    assert np.isin(wb[j], range(1, 6) if j == 0 else ["A", "B"]).all()
    assert np.isin(raw[j], range(1, 6) if j == 0 else ["A", "B"]).all()
    print(
        "Task", j + 1, "disagreements between study files", int(np.sum(raw[j] != wb[j]))
    )


def save(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def holm(raw):
    p = np.array(raw)
    o = np.argsort(p)
    return np.minimum(1, np.maximum.accumulate(p[o] * np.arange(len(o), 0, -1)))[
        o.argsort()
    ]


def pair_summary(P, Q):
    keep = (P != 0) & (Q != 0)
    a = P[keep]
    b = Q[keep]
    n = len(a)
    agree = np.count_nonzero(a == b)
    plus = np.count_nonzero(a == 1)
    plus2 = np.count_nonzero(b == 1)
    chance = plus * plus2 + (n - plus) * (n - plus2)
    return n, agree / n, (agree * n - chance) / (n * n - chance)


def tests(vals, kind, src):
    rs = []
    for i, j in itertools.combinations(range(3), 2):
        diff = np.round(vals[i] - vals[j], 12)
        r = stats.wilcoxon(
            diff,
            method="exact" if kind == "time" else "approx",
            correction=(kind != "time"),
            zero_method="wilcox",
        )
        if kind == "time":
            assert len(set(np.abs(diff))) == 8 and 0 not in diff
        rs.append(
            dict(
                measure=kind,
                source=src,
                tasks=f"{i + 1}-{j + 1}",
                nonzero=int(sum(diff != 0)),
                W=r.statistic,
                p=r.pvalue,
                tie_term=int(
                    sum(
                        q**3 - q
                        for q in np.unique(abs(diff[diff != 0]), return_counts=True)[1]
                    )
                ),
            )
        )
    for row, adj in zip(rs, holm([x["p"] for x in rs])):
        row.update(p_holm=adj)
    return rs


tim = np.array(
    [
        survey[[f"Timing {j}_{k}_Last Click" for k in range(1, 11)]].to_numpy(float)
        for j in range(1, 4)
    ]
)
assert tim.shape == (3, 8, 10) and np.all(np.isfinite(tim)) and np.all(tim > 0)
time = tim.mean(axis=2)
save(
    "time",
    [
        dict(
            task=i + 1,
            participants=len(r),
            items=10,
            mean_seconds=np.mean(r),
            sd_seconds=np.std(r, ddof=1),
            median_seconds=np.median(r),
        )
        for i, r in enumerate(time)
    ],
)
tests_out = tests(time, "time", "survey")
agreements = []
loo = []
items = []
statsfile = [
    "regression_comparative_agreement.csv",
    "comparative_task2_agreement.csv",
    "sameimage_task3_agreement.csv",
]
for src, data in [("analysis", wb), ("survey", raw)]:
    bytask = []
    for j, d in enumerate(data):
        if not j:
            x = np.vstack([codes, d])
            l, r = np.triu_indices(10, 1)
            x = np.sign(x[:, l] - x[:, r])
            for i, ratings in enumerate(d.T):
                count = np.bincount(ratings, minlength=6)[1:]
                items.append(
                    dict(
                        source=src,
                        task=1,
                        item=i + 1,
                        mean_A=sheets[0].iloc[i, 1],
                        mean_B="",
                        reference=codes[i],
                        count1=count[0],
                        count2=count[1],
                        count3=count[2],
                        count4=count[3],
                        count5=count[4],
                        mean=ratings.mean(),
                        votesA="",
                        votesB="",
                    )
                )
        else:
            a, b = sheets[j].iloc[:, 1:3].values.astype(float).T
            gt = np.sign(a - b)
            assert all(gt != 0)
            x = np.vstack([gt, np.where(d == "A", 1, -1)])
            for i, vote in enumerate(d.T):
                items.append(
                    dict(
                        source=src,
                        task=j + 1,
                        item=i + 1,
                        mean_A=a[i],
                        mean_B=b[i],
                        reference="A" if gt[i] > 0 else "B",
                        count1="",
                        count2="",
                        count3="",
                        count4="",
                        count5="",
                        mean="",
                        votesA=sum(vote == "A"),
                        votesB=sum(vote == "B"),
                    )
                )
        dyads = np.array(
            [pair_summary(x[i], x[k]) for i, k in itertools.combinations(range(9), 2)]
        )
        if src == "analysis":
            checked = pd.read_csv(p / "results/human_subject" / statsfile[j])
            assert np.allclose(
                np.round(dyads[:, 1:], 2), checked.iloc[:, 1:3].values.astype(float)
            )
        reference = dyads[:8]
        between = dyads[8:]
        bytask.append(between[:, 2])
        agreements.append(
            dict(
                source=src,
                task=j + 1,
                min_common=int(between[:, 0].min()),
                max_common=int(between[:, 0].max()),
                mean_common=between[:, 0].mean(),
                ref_observed=reference[:, 1].mean(),
                ref_kappa=reference[:, 2].mean(),
                observed=between[:, 1].mean(),
                kappa=between[:, 2].mean(),
                median_kappa=np.median(between[:, 2]),
            )
        )
    tests_out.extend(tests(bytask, "kappa", src))
    for i, j in itertools.combinations(range(3), 2):
        delta = bytask[j] - bytask[i]
        pairs = list(itertools.combinations(range(8), 2))
        values = [
            np.mean([x for x, pair in zip(delta, pairs) if h not in pair])
            for h in range(8)
        ]
        loo.append(
            dict(
                source=src,
                task_difference=f"{j + 1}-{i + 1}",
                mean=delta.mean(),
                min_omit_one=min(values),
                max_omit_one=max(values),
            )
        )
save("item-counts", items)
save("agreement", agreements)
save("signed-rank", tests_out)
save("leave-one-out", loo)
print("Verified 108 agreement records and exported aggregate summaries only.")
