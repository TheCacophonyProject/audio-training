#!/usr/bin/env bash
# Score every auto noise candidate sample with the combined probe:
#   1 build_auto_noise.py --dry-run lists every sample of every Master noise
#     track that passes the non noise track and birdnet checks
#     (--per-recording 0), nothing is written to the records
#   2 probe_auto_noise.py embeds them with the model the probe was trained on
#     and scores them, printing how many look like insects or birds
# Run it with nothing else on the GPUs or every CPU, the /data SSD drops out
# under that much load.
#   ./probe_auto_noise.sh
# Everything can be overridden, e.g. SPLITS="train validation test" ./probe_auto_noise.sh
# An existing sample list is reused, RELIST=1 makes it again (e.g. after new
# metadata or a different BIRDNET_CONF)
set -euo pipefail
cd "$(dirname "$0")"

TRAINING_DIR=${TRAINING_DIR:-/data2/audio-training/audio-training/training-data}
AUTO_NOISE_DIRS=${AUTO_NOISE_DIRS:-"/data/audio-data/audio-rec /data/audio-data/cacophony-noise/"}
BIRDNET_CONF=${BIRDNET_CONF:-0.05}
NAME=${NAME:-spectv12AutoNoiseCleanConfirmed}
MODEL=${MODEL:-train/checkpoints/$NAME/$NAME.keras}
WEIGHTS=${WEIGHTS:-val_pr_auc.weights.h5}
PROBE=${PROBE:-cacophony-embeddings/$NAME/probe-combined.joblib}
# splits to score, empty for all
SPLITS=${SPLITS:-train}
WORKERS=${WORKERS:-6}
OUT_DIR=${OUT_DIR:-auto-noise-probe}

mkdir -p "$OUT_DIR"
SAMPLES=$OUT_DIR/auto-noise-samples-all.csv
SCORES=$OUT_DIR/auto-noise-probe-$NAME.csv

for f in "$MODEL" "$PROBE"; do
    [[ -e $f ]] || { echo "Missing $f"; exit 1; }
done

if [[ -s $SAMPLES && -z ${RELIST:-} ]]; then
    # the list only changes with the metadata or the build_auto_noise args
    echo "==== 1 reusing the sample list $SAMPLES (RELIST=1 to make it again)"
else
    echo "==== 1 listing every auto noise sample to $SAMPLES"
    # shellcheck disable=SC2086 # AUTO_NOISE_DIRS is split on purpose
    python3 scripts/build_auto_noise.py "$TRAINING_DIR" -d $AUTO_NOISE_DIRS \
        --per-recording 0 --birdnet-conf "$BIRDNET_CONF" --dry-run \
        --samples-csv "$SAMPLES" 2>&1 | tee "$OUT_DIR/build-auto-noise.log"
fi

echo "==== 2 embedding and scoring them with $PROBE to $SCORES"
SPLIT_ARGS=()
if [[ -n "$SPLITS" ]]; then
    # shellcheck disable=SC2206 # split on purpose
    SPLIT_ARGS=(--split $SPLITS)
fi
python3 scripts/probe_auto_noise.py "$SAMPLES" --model "$MODEL" --weights "$WEIGHTS" \
    --probe "$PROBE" --out "$SCORES" --workers "$WORKERS" \
    "${SPLIT_ARGS[@]}" \
    2>&1 | tee "$OUT_DIR/probe-auto-noise.log"

echo "==== done, scores in $SCORES, summary at the end of $OUT_DIR/probe-auto-noise.log"
