#!/usr/bin/env bash
# Auto tag our own recordings and build them as an extra training dataset:
#   1. addtracks: BirdNET (3s windows, one at most every 1s), the BirdNET geo
#      species list (birdnet_geo, eBird codes) and $MODEL's scores on every
#      track. --overwrite removes earlier cacophony model scores, as
#      auto_tagger takes each label's max over all of a track's model results
#   2. auto_tagger --agreed-windows: on tracks nobody has tagged, a new 3s
#      window track wherever BirdNET and $MODEL agree on a bird (the geo list
#      drops birds not expected there), original tracks are left alone,
#      overlapping human tagged tracks' labels are added
#   3. build only those tags (--auto-tags only). Recordings in the main
#      build's validation / test, or sharing a split key (station, site...)
#      with one there, are left out, the rest go to train
# $MODEL's thresholds are tuned with its val_pr_auc weights so those are used.
# Paths can be overridden with environment variables e.g.
#   MODEL=spectv14Cap5000Xenov2-full ./cacophony_auto_tag.sh
# Run on cp with nothing else using the GPUs. TensorFlow shares the GPU with
# BirdNET, capped at addtracks' --tf-gpu-memory (2048MB) so BirdNET has room
set -euo pipefail
cd "$(dirname "$0")"

CACOPHONY_DIR=${CACOPHONY_DIR:-/data/audio-data/audio-rec}
# the main cacophony build's split, its validation / test stay held out
SPLIT=${SPLIT:-/data2/audio-training/audio-training/training-data/training-split.json}
OUT=${OUT:-/data2/audio-training/audio-training/cacophony-auto}
CHECKPOINTS=${CHECKPOINTS:-train/checkpoints}
MODEL=${MODEL:-spectv14Cap5000Xenov4}
WEIGHTS=${WEIGHTS:-val_pr_auc.weights.h5}
# shellcheck source=scripts/model_thresholds.sh
source scripts/model_thresholds.sh
THRESHOLDS=${THRESHOLDS:-$(thresholds_file "$CHECKPOINTS/$MODEL")}

# addtracks takes a long time, check everything is there first
for f in "$CHECKPOINTS/$MODEL/$MODEL.keras" "$CHECKPOINTS/$MODEL/$WEIGHTS" \
    "$THRESHOLDS" "$SPLIT"; do
    if [ ! -f "$f" ]; then
        echo "Missing $f"
        exit 1
    fi
done
mkdir -p logs

echo "$(date '+%F %T') addtracks $CACOPHONY_DIR, log logs/cacophony-addtracks.txt"
python3 addtracks.py "$CACOPHONY_DIR" \
    --model "$CHECKPOINTS/$MODEL/$MODEL.keras" --weights "$WEIGHTS" \
    --overwrite \
    --birdnet-overlap 2 --redo-birdnet \
    --no-perch \
    &> logs/cacophony-addtracks.txt

echo "$(date '+%F %T') auto_tagger, log logs/cacophony-auto-tags.txt"
python3 scripts/auto_tagger.py "$CACOPHONY_DIR" --agreed-windows \
    --thresholds "$THRESHOLDS" \
    &> logs/cacophony-auto-tags.txt

echo "$(date '+%F %T') build into $OUT, log logs/cacophony-auto-build.txt"
python3 build.py -d "$CACOPHONY_DIR" --auto-tags only \
    --held-out-split "$SPLIT" \
    "$OUT" &> logs/cacophony-auto-build.txt

echo "$(date '+%F %T') Done, train with --extra-dirs $OUT/training-data"
