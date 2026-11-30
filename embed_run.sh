#!/usr/bin/env bash
# Embeddings and the three probes for a model (embed_analyse.sh), then confirmed
# tracks, the builds and training (confirmed_build_train.sh). Stops if either
# fails. Run it with nothing else on the GPUs or every CPU, the /data SSD drops
# out under that much load.
# confirmed_build_train.sh runs as a dry run by default: it stops after counting
# what it would write to the metadata (and writing the disagreement csvs), so
# nothing is written, built or trained. WRITE_DRY_RUN= ./embed_run.sh for the
# real run.
#   ./embed_run.sh [model .keras] [train name]
set -euo pipefail
cd "$(dirname "$0")"

MODEL=${1:-train/checkpoints/spectv12AutoNoiseCleanConfirmed/spectv12AutoNoiseCleanConfirmed.keras}
TRAIN_NAME=${2:-spectv13Clean}
# ${..-} so WRITE_DRY_RUN= (empty) turns the dry run off
export WRITE_DRY_RUN=${WRITE_DRY_RUN-1}

./embed_analyse.sh "$MODEL"
./confirmed_build_train.sh "$MODEL" "$TRAIN_NAME"
