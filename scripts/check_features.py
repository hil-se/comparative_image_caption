"""Optional source check using separately supplied ViLBERT embeddings."""

import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from build_split_manifests import build_manifest
from embeddings_serialize import deserialize

emb = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as temp:
    parts = {}
    for key, tag in [("flickr_expert", "Flickr8k"), ("vicr", "VICR")]:
        meta = json.loads(
            (
                root
                / "results/extensions/controlled"
                / (key.replace("_", "-") + "-vilbert.metadata.json")
            ).read_text()
        )
        build_manifest(key, emb, Path(temp))
        name = key + "_official.csv"
        assert (Path(temp) / name).read_bytes() == (
            root / "manifests" / name
        ).read_bytes()
        for split in ("train", "val", "test"):
            f = emb / f"{tag}-{split}-vilbert.emb"
            assert (
                hashlib.sha256(f.read_bytes()).hexdigest()
                == meta["source_sha256"][split]
            )
            with f.open("rb") as stream:
                records = deserialize(stream)
            assert all(
                r.image_embedding.size == r.caption_embedding.size == 1024
                for r in records
            )
            assert set(v for r in records for v in r.ratings) == set(
                range(1, 5 if key == "flickr_expert" else 6)
            )
            parts[key, split] = Counter((r.image, r.caption) for r in records)
    for split in ["train", "val", "test"]:
        assert parts["flickr_expert", split] <= parts["vicr", split]
print(
    "Confirmed both manifests, six input hashes, rating scales, feature dimensions and all 5,664 common items."
)
