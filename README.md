# Modeling Image-Caption Rating from Comparative Judgments

This repository contains the controlled ViLBERT and CLIP experiments, the matched same-image evaluation, and aggregate results from the eight-person annotation study. The checks below rebuild the paper's tables from archived results without a GPU, network access, or participant-level records.

## Reproduce the paper

Use Python 3.12. Run these commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py --out verified-results
```

The last command checks file integrity, restores the split counts and sampled comparisons, and writes fresh summaries under `verified-results/`. It does not train models. For a one-epoch training check and the full protocol, see [Training and provenance](docs/extension_experiments.md). See [Detailed results](docs/extension_results.md) for the numerical checks and limitations.

| Paper | Results | Reproduction |
|---|---|---|
| §4.1 and Appendix A, Table 10 | [Split counts](results/rq1/split-counts.csv) | [Manifest builder](src/build_split_manifests.py) and [feature checks](scripts/check_features.py) |
| RQ1, Figure 3, Tables 2–4 and 12 | [Budgets](results/rq1/budgets.csv), [correlations](results/rq1/summaries.csv), [tests](results/rq1/tests.csv) | [Controlled training](src/run_extension_experiments.py) and [RQ1 checks](scripts/check_rq1.py) |
| RQ2, Tables 5–6 | [Seed results](results/rq2/matched-seeds.csv), [accuracy](results/rq2/accuracy.csv), [20 comparisons](results/rq2/holm-tests.csv) | [Matched training](src/fit_matched.py) and [RQ2 checks](scripts/check_rq2.py) |
| RQ3, Tables 7–9 and 13–14 | [Item counts](results/rq3/item-counts.csv), [agreement](results/rq3/agreement.csv), [time](results/rq3/time.csv), [tests](results/rq3/signed-rank.csv) | [Aggregate checks](scripts/check_rq3.py) |

## RQ1 · When does m = n?

One item is one image and one caption. An image with three captions contributes three items. For a training split of **n** items, **m** counts distinct unordered comparisons. The requested multiplier **N** determines `m = max(1, round(N * n))`. At **N = 1, m = n**. The validation split uses its own size. The paper's Figure 3 uses M for m and n_train for n.

| Split budget | Flickr-Expert train | Validation | VICR train | Validation |
|---|---:|---:|---:|---:|
| N = 0.5 | 1,846 | 405 | 5,088 | 1,155 |
| **N = 1** | **3,693** | **810** | **10,175** | **2,310** |
| N = 5 | 18,465 | 4,050 | 50,875 | 11,550 |
| RQ2 matched comparison count | 4,723 | 989 | 5,066 | 1,073 |

RQ1 compares items with different images and unequal rounded ratings. The sampler rejects duplicates, including reversed pairs. Each comparison uses two items. At m = n, items occur twice on average, and some items are unused. [Reconstructed coverage](results/rq1/coverage-at-one.csv) gives the counts for seeds 0–9. Rounding uses the nearest even integer at exact half steps.

The six [controlled result files](results/extensions/controlled/) contain 880 runs across all settings. Figure 3 uses the 14 ViLBERT budgets with N from 0.1 through 1.0 by tenths, then 2, 3, 4 and 5. CLIP ViT-B/32 is the additional regression baseline in Table 2. The archived extra CLIP settings are excluded from the ViLBERT sweep.

## RQ2 · Matched same-image comparisons

Within each split, enumerate every unordered same-image pair with unequal rounded ratings. Match the different-image training and validation counts separately to those totals. The regression baseline uses direct ratings. The four ranking models vary the type of pair and the loss. Each scorer sees the same 1,488 held-out comparisons on Flickr-Expert or 1,701 on VICR.

| Training | Objective | Flickr-Expert accuracy | VICR accuracy |
|---|---|---:|---:|
| Individual ratings | Regression | 0.8296 ± 0.0114 | 0.8377 ± 0.0062 |
| Different images | Hinge | 0.8440 ± 0.0084 | 0.8330 ± 0.0077 |
| Different images | Bradley–Terry | 0.8421 ± 0.0087 | 0.8375 ± 0.0073 |
| Same image | Hinge | 0.8385 ± 0.0102 | 0.8387 ± 0.0063 |
| Same image | Bradley–Terry | 0.8446 ± 0.0053 | 0.8393 ± 0.0088 |

These are means and sample standard deviations over ten seeds. Run `python src/compare_same_image.py` to regenerate the matched comparison from 60 archived scores and [40 additional fits](results/rq2/fits/). None of the 20 paired comparisons passes 0.05 after one Holm adjustment across both datasets. The smallest adjusted p is 0.0543.

## RQ3 · Human evaluation

| Task | Mean time per question | Mean observed agreement | Mean Cohen’s κ |
|---|---:|---:|---:|
| Direct ratings converted to preferences | 10.16 s | 0.85 | 0.69 |
| Different-image choices | 9.60 s | 0.95 | 0.85 |
| Same-image choices | 9.52 s | 0.90 | 0.78 |

The public study results contain question counts and summary statistics. Individual responses, identifiers, locations, and timing histories are excluded. The workbook and survey export differ on two of 240 answers. Appendix D reports sensitivity to the source. Agreement comparisons share raters and are exploratory.

## Data and model inputs

Flickr-Expert uses a 1–4 scale. VICR uses 1–5. We round each item's mean rating for both regression and derived comparisons. All captions of a given image stay in one split. The datasets share all 5,664 Flickr-Expert items used here, with identical split assignments, including 200 common test images. We train the datasets separately.

The full repository retains the original fixed ViLBERT embeddings. To check them, run `python scripts/check_features.py src/embeddings`. All default checks also work from a compact review copy without these large files. Use source data under the permissions of their providers.

### Regression

![The network predicts a rounded rating from one image and caption.](docs/regression_framework.png)

### Comparative learning

![A shared scorer compares two items using the difference between their scores.](docs/comparative_framework.png)
