#!/usr/bin/env bash
# Embeddings and the three probes for a model (embed_analyse.sh), then confirmed
# tracks and the builds (confirmed_build.sh), no training. Stops if either
# fails. Run it with nothing else on the GPUs or every CPU, the /data SSD drops
# out under that much load.
# confirmed_build.sh runs as a dry run by default: it stops after counting
# what it would write to the metadata (and writing the disagreement csvs), so
# nothing is written or built. WRITE_DRY_RUN= ./embed_run.sh for the
# real run.
#   ./embed_run.sh [model .keras]
set -euo pipefail
cd "$(dirname "$0")"

MODEL=${1:-train/checkpoints/spectv12AutoNoiseCleanConfirmed/spectv12AutoNoiseCleanConfirmed.keras}
# ${..-} so WRITE_DRY_RUN= (empty) turns the dry run off
export WRITE_DRY_RUN=${WRITE_DRY_RUN-1}

./embed_analyse.sh "$MODEL"
./confirmed_build.sh "$MODEL"
