#!/usr/bin/env bash
# Make the tier1 training dataset, no training. See Tier1Tagging.md.
#   ./tier1_data.sh [--skip-metadata] [--skip-predictions]
#   1 tier1meta.py     metadata for clips without any, with the birds people
#                      tagged from each folder's csv, others are left as they are
#   2 auto_tagger.py   --restore-only: the last run's window tracks out, so the
#                      models see the original tracks
#   3 addtracks.py     $BASE's and BirdNET's predictions on every clip, 3s
#                      windows 1s apart. $BASE's replace all earlier cacophony
#                      predictions, BirdNET is only redone where it was run with
#                      other settings
#   4 auto_tagger.py   --hinted: each bird people tagged on a clip put on its
#                      most likely 3s window, and on every other window BirdNET
#                      or $BASE finds it in, as new tracks
#   5 build.py         from only those window tracks into $TIER1_OUT (replacing
#                      the last build), with $TIER1_SPLIT's split so its
#                      recordings stay in the same set, others are split randomly
# then train with $TIER1_OUT/training-data as --second-dataset-dir
# --skip-metadata leaves out 1. --skip-predictions leaves out 2 and 3 to retag
# and rebuild from the saved predictions, which must be $BASE's as its thresholds
# are used. New clips have none, so their birds aren't placed and aren't used.
# BASE is the model that tags e.g. BASE=spectv15All ./tier1_data.sh
# Run on cp with nothing else training.
set -euo pipefail
cd "$(dirname "$0")"

TIER1=${TIER1:-/data2/audio-training/tier1}
TIER1_SPLIT=${TIER1_SPLIT:-/data2/audio-training/audio-training/tier1/training-data/training-split.json}
TIER1_OUT=${TIER1_OUT:-/data2/audio-training/audio-training/tier1-hinted}
CHECKPOINTS=${CHECKPOINTS:-train/checkpoints}
BASE=${BASE:-spectv14Cap5000Xenov4Autov3}
# the thresholds are tuned with the val_pr_auc weights
WEIGHTS=val_pr_auc.weights.h5

METADATA=1
PREDICTIONS=1
for arg in "$@"; do
    case $arg in
        --skip-metadata) METADATA= ;;
        --skip-predictions) PREDICTIONS= ;;
        *)
            echo "Usage: $0 [--skip-metadata] [--skip-predictions]" >&2
            exit 1
            ;;
    esac
done

# the steps take a long time, check everything is there first
# shellcheck source=scripts/model_thresholds.sh
source scripts/model_thresholds.sh
THRESHOLDS=$(thresholds_file "$CHECKPOINTS/$BASE")
needed=("$THRESHOLDS" "$TIER1_SPLIT")
if [[ -n "$PREDICTIONS" ]]; then
    needed+=("$CHECKPOINTS/$BASE/$BASE.keras" "$CHECKPOINTS/$BASE/$WEIGHTS"
        "$CHECKPOINTS/$BASE/metadata.txt")
fi
for f in "${needed[@]}"; do
    if [[ ! -f "$f" ]]; then
        echo "No $f" >&2
        exit 1
    fi
done
if [[ ! -d "$TIER1" ]]; then
    echo "No $TIER1" >&2
    exit 1
fi
mkdir -p logs

if [[ -n "$METADATA" ]]; then
    echo "$(date '+%F %T') metadata, log logs/tier1-metadata.txt"
    python3 scripts/tier1meta.py "$TIER1" &> logs/tier1-metadata.txt
    # e.g. "Train_001: 12 made"
    grep -E " Train_[0-9]+: [0-9]+ " logs/tier1-metadata.txt | sed 's/.*INFO */  /' || true
fi

if [[ -n "$PREDICTIONS" ]]; then
    echo "$(date '+%F %T') removing old hint tracks, log logs/tier1-hint-restore.txt"
    python3 scripts/auto_tagger.py "$TIER1" --hinted --restore-only \
        &> logs/tier1-hint-restore.txt

    # --overwrite: auto_tagger.py uses every cacophony model's results on a
    # track, so earlier models' have to go. --no-geo: the geo list would drop
    # birds it doesn't expect, and the hints already say which birds are there
    echo "$(date '+%F %T') addtracks with $BASE, log logs/tier1-addtracks.txt"
    python3 addtracks.py "$TIER1" \
        --model "$CHECKPOINTS/$BASE/$BASE.keras" --weights "$WEIGHTS" \
        --overwrite \
        --birdnet-overlap 2 --redo-birdnet \
        --no-geo \
        --no-perch \
        &> logs/tier1-addtracks.txt
    # it carries on past recordings it can't do, they keep what they had
    echo "$(date '+%F %T') addtracks failures: $(grep -ciE ' (failed on|could not load) ' logs/tier1-addtracks.txt || true)"
fi

echo "$(date '+%F %T') auto_tagger --hinted, log logs/tier1-hinted.txt"
# --thresholds: the model's tuned threshold per label, for the other windows
# a bird is also put in where the model (rather than BirdNET >= 0.5) finds it
python3 scripts/auto_tagger.py "$TIER1" --hinted --thresholds "$THRESHOLDS" \
    &> logs/tier1-hinted.txt

# --no-filter: BirdNET or the model already placed every window, without perch
# results the bird filter would drop the model's where BirdNET hears no bird
echo "$(date '+%F %T') build into $TIER1_OUT, log logs/tier1-hinted-build.txt"
python3 build.py -d "$TIER1" --auto-tags only --skip-track-sources tier1 --no-filter \
    --split-file "$TIER1_SPLIT" \
    "$TIER1_OUT" \
    &> logs/tier1-hinted-build.txt

echo "$(date '+%F %T') Done, train with --second-dataset-dir $TIER1_OUT/training-data/"
