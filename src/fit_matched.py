"""Fit both different-image objectives for one dataset and seed with RQ2 pair counts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from run_extension_experiments import (
    PairData,
    SplitData,
    build_pairwise_model,
    callbacks,
    generate_general_pairs,
    generate_same_image_pairs,
    load_splits,
    pair_dataset,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", choices=("flickr_expert", "vicr"))
parser.add_argument("seed", type=int, choices=range(10))
parser.add_argument("embeddings", type=Path)
parser.add_argument("meta", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
metadata = json.loads(args.meta.read_text())
tf.config.experimental.enable_op_determinism()
assert tf.__version__ == metadata["tensorflow_version"]
assert tf.config.list_physical_devices("GPU")
_, splits, hashes = load_splits(
    args.dataset, args.embeddings, "vilbert", "rounded_mean"
)
assert hashes == metadata["source_sha256"]
expected = (4723, 989, 1488) if args.dataset == "flickr_expert" else (5066, 1073, 1701)
sources = {}
sampled = {}
indices = {}
for split_name, expected_count in zip(("train", "val", "test"), expected):
    split = splits[split_name]
    indexed = SplitData(
        np.arange(len(split)).reshape(-1, 1), split.ratings, split.images
    )
    same = generate_same_image_pairs(indexed)
    assert len(same) == expected_count
    pairs = (
        same
        if split_name == "test"
        else generate_general_pairs(
            indexed, len(same), args.seed + (1_000_000 if split_name == "val" else 0)
        )
    )
    a, b = pairs.first.ravel(), pairs.second.ravel()
    assert np.all((split.images[a] == split.images[b]) == (split_name == "test"))
    assert len(set(zip(np.minimum(a, b), np.maximum(a, b)))) == expected_count
    assert np.all(split.ratings[a] != split.ratings[b])
    assert np.array_equal(pairs.labels, np.sign(split.ratings[a] - split.ratings[b]))
    indices[split_name] = np.column_stack((a, b, pairs.labels)).astype("<i8")
    sampled[split_name] = PairData(split.features[a], split.features[b], pairs.labels)
    sources[split_name] = hashlib.sha256(indices[split_name].tobytes()).hexdigest()

for objective in ("hinge", "bradley_terry"):
    target = args.output / f"{args.dataset}-{args.seed}-{objective}.npz"
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(args.seed)
    model = build_pairwise_model(
        splits["train"].features.shape[1], objective, 0.001, 1.0
    )
    history = model.fit(
        pair_dataset(sampled["train"], 256, args.seed, shuffle=True),
        validation_data=pair_dataset(sampled["val"], 256, args.seed, shuffle=False),
        epochs=500,
        callbacks=callbacks(15),
        verbose=0,
    )
    test = sampled["test"]
    a = model.encoder.predict(test.first, batch_size=256, verbose=0).ravel()
    b = model.encoder.predict(test.second, batch_size=256, verbose=0).ravel()
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    correct = int(np.count_nonzero(np.where(a - b > 0, 1, -1) == test.labels))
    info = dict(
        dataset=args.dataset,
        seed=args.seed,
        objective=objective,
        correct=correct,
        epochs=len(history.history["loss"]),
        tensorflow=tf.__version__,
        numpy=np.__version__,
        hashes=hashes,
        pair_hashes=sources,
    )
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        info=json.dumps(info),
        first=a,
        second=b,
        **indices,
        loss=history.history["loss"],
        val_loss=history.history["val_loss"],
    )
    tmp.replace(target)
    print(
        f"{target.name} {correct}/{len(test)} after {info['epochs']} epochs", flush=True
    )
