# Numerical results and scope

The paper evaluates a common prediction head on fixed features. We fit standardization on training items alone. Hinge and Bradley–Terry use identical pairs for each seed. Validation uses seed s + 1,000,000 when training uses s. Tied rounded ratings are discarded. A tied model score selects the second item.

## Tables 2–4 · Test correlations and statistical comparisons

Each entry is the mean ± sample standard deviation across ten runs. Ranking rows use N = 1, so the number of training comparisons equals the number of training items.

| Dataset | Representation and objective | Pearson | Spearman | Kendall τ-c |
|---|---|---:|---:|---:|
| Flickr-Expert | CLIP regression | 0.6583 ± 0.0124 | 0.5772 ± 0.0175 | 0.4601 ± 0.0147 |
| Flickr-Expert | ViLBERT regression | 0.7657 ± 0.0090 | 0.6624 ± 0.0172 | 0.5366 ± 0.0144 |
| Flickr-Expert | ViLBERT hinge | 0.7278 ± 0.0188 | 0.6626 ± 0.0066 | 0.5364 ± 0.0063 |
| Flickr-Expert | ViLBERT Bradley–Terry | 0.7333 ± 0.0148 | 0.6684 ± 0.0077 | 0.5414 ± 0.0067 |
| VICR | CLIP regression | 0.8372 ± 0.0045 | 0.8342 ± 0.0036 | 0.7389 ± 0.0044 |
| VICR | ViLBERT regression | 0.9035 ± 0.0024 | 0.8844 ± 0.0025 | 0.8059 ± 0.0039 |
| VICR | ViLBERT hinge | 0.8652 ± 0.0145 | 0.8783 ± 0.0019 | 0.7969 ± 0.0030 |
| VICR | ViLBERT Bradley–Terry | 0.8757 ± 0.0058 | 0.8786 ± 0.0025 | 0.7975 ± 0.0041 |

The 12 Welch comparisons favor regression on Pearson for both datasets and on both rank metrics for VICR. Pairing regression and ranking by seed gives the same decisions. The six signed-rank comparisons of objectives do not reach significance after correction. Each test family has its own Holm correction. See [all contrasts](../results/rq1/tests.csv).

## Figure 3 and Table 12 · Pair budgets

On Flickr-Expert both mean rank correlations first exceed the regression means at N = 0.7 for Bradley–Terry and N = 0.8 for hinge. On VICR only Bradley–Terry crosses both at N = 4, falling back below at N = 5. Crossings describe the observed grid and do not establish equivalence or a minimum budget. [Sweep summaries](../results/rq1/sweep.csv) reproduce the first crossings and the fraction of gain by N = 0.5.

## Tables 5–6 · Fixed same-image test pairs

Of the possible within-image training pairs, removing tied rounded ratings leaves 9,566 − 4,843 = 4,723 on Flickr-Expert and 10,210 − 5,144 = 5,066 on VICR. The four ranking conditions match these counts and the independent validation counts. The [split audit](../results/rq2/split-audit.csv) checks overlap by ID and image filename.

The recomputation checks each saved pair array and its hash, recomputes accuracy for the 40 new fits from test predictions, and combines them with 60 archived runs. The [paired tests](../results/rq2/holm-tests.csv) compare ten runs per model on the same test images. Their variation reflects random seeds on a fixed test set.

## Tables 7–9 and 13–14 · Human judgments

Each of eight people answered ten questions per task. Task 1 compares the order of all 45 item pairs, dropping ties by either rater. This leaves 15–33 common strict comparisons per rater pair. Tasks 2 and 3 elicit binary choices directly. We average agreement and kappa over 28 rater pairs. The study key defines a separate reference comparison. For example, the second Task 1 stimulus has an original mean of 1.60 and a key of 1.

We use the last click on every question. Exact paired signed-rank tests on participant means give Holm-adjusted p = 1.000 for all three timing differences. Mean kappa by task is 0.686, 0.853 and 0.776 in the analysis workbook. Adjusted p values for tasks 1–2, 1–3 and 2–3 are 0.0294, 0.2716 and 0.3862. The rater pairs overlap, so these tests are exploratory.

The survey export differs on Task 1 question 10 and Task 2 question 1. With those two changes the means are 0.684, 0.934 and 0.776, and adjusted p values are 0.00013, 0.136 and 0.010. The task ordering is unchanged. The comparison of tasks 2 and 3 is sensitive to the source. [Aggregate files](../results/rq3/) include both analyses and leave-one-rater-out ranges.

The aggregate checks verify published probabilities and counts. Rater-specific agreement and individual response times cannot be reconstructed from the public summaries.
