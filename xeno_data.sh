#!/usr/bin/env bash
# Download the xeno-canto recordings, tag them and build them as an extra
# training dataset, so labels only xeno-canto has enough of (e.g. skylar) can
# be trained. See XenoCantoTagging.md.
#   ./xeno_data.sh [--skip-download] [--skip-predictions]
#   1 xeno_rare_labels.py  up to 300 recordings per label, ones already
#                          downloaded count so only missing ones are fetched.
#                          Needs an API key, XENO_CANTO_KEY or xenokey.txt
#   2 auto_tagger.py       --restore-only: undo the last run (window tracks,
#                          shrunk tracks) so the models see the original tracks
#   3 addtracks.py         tracks for new recordings, then BirdNET and $BASE's
#                          scores on every track, replacing earlier models'
#   4 auto_tagger.py       the folder's bird on the tracks it's found on, tracks
#                          shrunk to where it is, other birds on their own 3s
#                          window tracks
#   5 build.py             with those tags, all of it for training
# then train with $XENO_OUT/training-data in train.sh's --extra-dirs
# --skip-predictions leaves out 2 and 3 to retag and rebuild from the saved
# predictions, which must be $BASE's as its thresholds are used. New recordings
# have none, so not after a download.
# BASE is the model that tags e.g. BASE=spectv15All ./xeno_data.sh
# Run on cp with nothing else training.
set -euo pipefail
cd "$(dirname "$0")"

XENO_DIR=/data/audio-data/xenocanto
XENO_OUT=/data2/audio-training/audio-training/xenocanto
CHECKPOINTS=train/checkpoints
BASE=${BASE:-spectv14Cap5000Xenov4Autov3}
# the thresholds are tuned with the val_pr_auc weights
WEIGHTS=val_pr_auc.weights.h5
# shellcheck source=scripts/model_thresholds.sh
source scripts/model_thresholds.sh
THRESHOLDS=$(thresholds_file "$CHECKPOINTS/$BASE")

DOWNLOAD=1
PREDICTIONS=1
for arg in "$@"; do
    case $arg in
        --skip-download) DOWNLOAD= ;;
        --skip-predictions) PREDICTIONS= ;;
        *)
            echo "Usage: $0 [--skip-download] [--skip-predictions]" >&2
            exit 1
            ;;
    esac
done
if [[ -n "$DOWNLOAD" && -z "$PREDICTIONS" ]]; then
    echo "New recordings need predictions, use --skip-download with --skip-predictions" >&2
    exit 1
fi

# the steps take a long time, check everything is there first
needed=("$THRESHOLDS")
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
if [[ -n "$DOWNLOAD" && -z "${XENO_CANTO_KEY:-}" && ! -s xenokey.txt ]]; then
    echo "No xeno-canto API key, set XENO_CANTO_KEY or put it in xenokey.txt" >&2
    exit 1
fi
mkdir -p logs

if [[ -n "$DOWNLOAD" ]]; then
    echo "$(date '+%F %T') downloading into $XENO_DIR, log logs/xeno-download.txt"
    python3 scripts/xeno_rare_labels.py "$XENO_DIR" &> logs/xeno-download.txt
fi

if [[ -n "$PREDICTIONS" ]]; then
    echo "$(date '+%F %T') removing the last run's tags, log logs/xeno-restore.txt"
    python3 scripts/auto_tagger.py "$XENO_DIR"/*/ --restore-only \
        &> logs/xeno-restore.txt

    # BirdNET windows overlap 2s (one at most every 1s) so a window track is
    # close to where its bird is. --redo-birdnet redoes tracks done with other
    # settings. --no-geo: with the geo list, species it doesn't expect are
    # dropped from windows where BirdNET finds one it does, e.g. the related
    # species it gives for our birds (BIRDNET_ALIASES). --overwrite replaces
    # earlier models' scores, auto_tagger.py uses every model's. The cacophony
    # model (TensorFlow) runs on the second GPU, BirdNET on the first
    echo "$(date '+%F %T') addtracks with $BASE, log logs/xeno-addtracks.txt"
    python3 addtracks.py "$XENO_DIR" \
        --model "$CHECKPOINTS/$BASE/$BASE.keras" --weights "$WEIGHTS" \
        --overwrite \
        --birdnet-overlap 2 --redo-birdnet \
        --no-geo \
        --tf-gpu 1 \
        --no-perch \
        &> logs/xeno-addtracks.txt
    # it carries on past recordings it can't do
    echo "$(date '+%F %T') addtracks failures: $(grep -ciE ' (failed on|could not load) ' logs/xeno-addtracks.txt || true)"
fi

# --no-geo as addtracks: only recordings predicted before it have a geo list
# saved. A bird only BirdNET finds is just a soft label, unless it's the
# recording's own
echo "$(date '+%F %T') auto_tagger, log logs/xeno-auto-tags.txt"
python3 scripts/auto_tagger.py "$XENO_DIR"/*/ \
    --thresholds "$THRESHOLDS" \
    --both-tags --window-tracks --shrink-tracks --no-geo \
    &> logs/xeno-auto-tags.txt

# --no-filter: BirdNET or the model already placed every tag, the bird filter
# would drop the model's where BirdNET hears no bird.
# no test set so the test set stays our own. sonthr1 only
# from tags BirdNET and the model agree on as BirdNET alone over tagged it,
# other labels from either (on some e.g. rebdot1 BirdNET hardly ever agrees)
echo "$(date '+%F %T') build into $XENO_OUT, log logs/xeno-build.txt"
python3 build.py -d "$XENO_DIR" --no-test --auto-tags include --no-filter \
    --tag-from both --tag-from-labels sonthr1 \
    "$XENO_OUT" &> logs/xeno-build.txt

# xeno-canto only adds training data, validation stays our own: move the
# build's validation records into train, prefixed val-
shopt -s nullglob
for f in "$XENO_OUT"/training-data/validation/*.tfrecord; do
    mv "$f" "$XENO_OUT/training-data/train/val-$(basename "$f")"
done
shopt -u nullglob

echo "$(date '+%F %T') Done, train with --extra-dirs $XENO_OUT/training-data"
