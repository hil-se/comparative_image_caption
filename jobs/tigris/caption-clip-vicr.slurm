#!/bin/bash -l
#SBATCH --clusters=tigris
#SBATCH --partition=tigris
#SBATCH --account=rc-onboard
#SBATCH --job-name=caption-clip-vicr
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=caption-clip-vicr-%j.out
#SBATCH --error=caption-clip-vicr-%j.err

set -euo pipefail

spack env activate default-ml-aarch64-25050701
artifact_root="${CAPTION_ARTIFACT_ROOT:-${SLURM_SUBMIT_DIR}/artifacts}"
export HF_HOME="${artifact_root}/huggingface"

cd "${SLURM_SUBMIT_DIR}"
python src/clip_embeddings.py \
    --dataset vicr \
    --source-dir src/embeddings \
    --output-dir "${artifact_root}/embeddings/clip-vit-b32" \
    --image-cache "${artifact_root}/datasets/coco-cache" \
    --flickr8k-root "${artifact_root}/datasets/flickr8k" \
    --coco-root "${artifact_root}/datasets/coco2014/val2014" \
    --model-name openai/clip-vit-base-patch32 \
    --revision 8092f5b35a22023f7a822152e20837ac59cb91a3 \
    --batch-size 256 \
    --overwrite
