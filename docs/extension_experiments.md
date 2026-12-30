# Reproduction and training

Run the commands in the [main guide](../README.md) to verify the archived results. The paths in the output guide start under the directory passed to `--out`, except for the study inputs in the repository.

## Output guide

- `rq1/split-counts.csv`, `budgets.csv` and `coverage-at-one.csv` give the counts. `summaries.csv` includes all archived settings, including extra CLIP conditions. The manuscript uses CLIP only for the regression baseline. Filter ViLBERT to `pair_condition=different_image` for the sweep.
- `rq1/tests.csv` reports the 12 Welch contrasts, a 12-test paired sensitivity check and six signed-rank contrasts. Each family is corrected separately. `sweep.csv` reports the first simultaneous rank crossing and the fraction of gain at N=0.5. Both are descriptive.
- `rq2/matched-seeds.csv`, `accuracy.csv`, `holm-tests.csv` and `split-audit.csv` support the matched analysis. Multiply the accuracy differences by 100 for percentage points.
- `results/rq3/` contains counts, agreement, timing, leave-one-rater-out ranges, and rank statistics. The source called `analysis` is the workbook underlying the archived agreement results. The `survey` sensitivity analysis uses the export. They differ on Task 1 question 10 and Task 2 question 1. All timing estimates use elapsed time to the last click. `rq3/signed-rank-check.csv` independently recovers probabilities from the reported rank sums, nonzero counts and tie corrections.
- For absolute nonzero difference tie groups of sizes t, `tie_term` is the sum of t³ − t. It adjusts the variance of the signed-rank statistic for the exploratory agreement tests. Exact timing tests enumerate 256 sign assignments. Aggregate data do not recover the paired observations.

## Optional input checks

The ViLBERT feature files use the names `Flickr8k-{train,val,test}-vilbert.emb` and `VICR-{train,val,test}-vilbert.emb`. The full checkout stores these files in `src/embeddings`. The following check regenerates both manifests, compares all six input hashes and checks the 5,664 shared items.

```sh
python scripts/check_features.py src/embeddings
```

Study custodians can rebuild aggregates in a secure workspace with `openpyxl` and the private study folder. The script reads the original study files locally and checks all 108 pair and reference records. Keep these inputs outside this archive. The published aggregate tables omit identifiers, response histories and individual timings.

```sh
python -m pip install openpyxl
python scripts/private_study.py /path/to/controlled-study /path/to/private-check
```

## Optional model training

All reported runs use seeds 0–9, batch size 256, an initial learning rate of 0.001, up to 500 epochs, early stopping with patience 15 and a hinge margin of 1. The validation sampler adds 1,000,000 to the training seed. The full sweep uses both commands below for each dataset. The first includes the same-image models. The second adds the fractional budgets.

For a single RQ1 condition, run `python src/compare.py` for both ranking objectives at N = 1 or `python src/regression.py` for direct regression. These scripts default to VICR. To switch datasets, add `--dataset flickr_expert --output new-runs/flickr.csv`. Use a distinct output path for each command.

Use a separate training environment compatible with TensorFlow 2.16.1 and its NumPy requirements. The audit environment above is for computations on archived data. Supply authorized embeddings under `src/embeddings` or adjust the input directory. Keep new results separate from archived inputs.

```sh
for dataset in flickr_expert vicr
do
  python src/run_extension_experiments.py --dataset "$dataset" \
    --representation vilbert --embedding-tag vilbert --rating-mode rounded_mean \
    --objectives regression,hinge,bradley_terry --n-values 1,2,3,4,5 \
    --output "new-runs/$dataset-vilbert.csv"
  python src/run_extension_experiments.py --dataset "$dataset" \
    --representation vilbert --embedding-tag vilbert --rating-mode rounded_mean \
    --objectives hinge,bradley_terry --skip-same-image-models \
    --n-values 0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9 \
    --output "new-runs/$dataset-vilbert-fractional.csv"
done
```

For a CLIP regression run, supply the matching CLIP features using `--embeddings-dir`, `--representation clip-vit-b32`, `--embedding-tag openai-clip-vit-base-patch32`, `--objectives regression` and `--skip-same-image-models`. The optional feature extractor `src/clip_embeddings.py` requires a compatible PyTorch and Transformers environment and access to the original images and model. It may download inputs when run. See its help for local roots and cache options.

To refit the 40 additional different-image models with the original matching procedure, use the recorded TensorFlow version, a compatible GPU and matching ViLBERT input hashes. Each invocation fits both ranking losses.

```sh
for dataset in flickr_expert vicr
do
  stem=$(printf '%s' "$dataset" | tr '_' '-')
  for seed in 0 1 2 3 4 5 6 7 8 9
  do
    python src/fit_matched.py "$dataset" "$seed" src/embeddings \
      "results/extensions/controlled/$stem-vilbert.metadata.json" new-runs/fits
  done
done
python scripts/check_rq2.py . new-runs/fits new-runs/rechecked
```

The RQ2 checker compares against the archived regression and same-image models and tests whether the published findings reproduce. Numerical differences can arise with other training software or hardware. To recompute the original tables, use the default verifier with the saved fits.

## Provenance and limits

The integer and fractional results remain in separate files. The two fractional metadata files were reconstructed from saved outputs and matching integer-run settings. Their flags remain intact. The release copy strips hostnames, jobs, local paths and repository identifiers from run metadata. All numerical fit arrays are unchanged. The repository includes ViLBERT features. The compact version omits the feature binaries. Neither version includes raw images, the private study records or CLIP features. Archival consistency checks cannot certify how participants were recruited or which of the two disputed responses was originally intended.
