#!/usr/bin/env bash
# Tag the xeno-canto downloads, build them and train from scratch as
# spectv14Cap5000Xenov2-full was (--label-cap 5000, 25 epochs) with the xeno
# build as an extra dir, so labels only xeno-canto has enough of (e.g. skylar)
# are trained. Secondary birds go on their own 3s BirdNET window tracks and
# tracks are shrunk to where their bird was found, see scripts/xeno_auto_tags.py.
# Run on cp with nothing else training.
set -euo pipefail
cd "$(dirname "$0")"

XENO_DIR=/data/audio-data/xenocanto
XENO_OUT=/data2/audio-training/audio-training/xenocanto
TRAINING_DIR=/data2/audio-training/audio-training/training-data
CHECKPOINTS=train/checkpoints
BASE=spectv14Cap5000Xenov2-full
NAME=spectv14Cap5000Xenov3

# undo an earlier xeno_auto_tags run (window tracks, shrunk tracks) so
# addtracks sees the original tracks
python3 scripts/xeno_auto_tags.py "$XENO_DIR"/* --restore-only \
    &> logs/xeno-restore.txt

# tracks, BirdNET and model scores. BirdNET windows overlap 2s (one at most
# every 1s) so a window track is close to where its bird is, --redo-birdnet
# redoes tracks done with the old 1s overlap. --overwrite replaces the old
# spectv14Cap scores, the thresholds below are $BASE's. The cacophony model
# (TensorFlow) runs on the second GPU, BirdNET on the first
python3 addtracks.py "$XENO_DIR" \
    --model $CHECKPOINTS/$BASE/$BASE.keras \
    --overwrite \
    --birdnet-overlap 2 --redo-birdnet \
    --tf-gpu 1 \
    --no-perch \
    &> logs/xeno-addtracks.txt

python3 scripts/xeno_auto_tags.py "$XENO_DIR"/* \
    --thresholds $CHECKPOINTS/$BASE/confusion-val_loss-thresholds-matches.npz \
    --both-tags --window-tracks --shrink-tracks \
    &> logs/xeno-auto-tags.txt

# no test set so the test set is the same as spectv14Cap5000's. Only tags
# BirdNET and the model agree on (BirdNET's alone for labels the model lacks)
python3 build.py -d "$XENO_DIR" --no-test --tag-from both "$XENO_OUT" &> logs/xeno-build.txt

# --extra-dirs replaces train.sh's so the animal dirs are repeated, --run-name
# as a name after --extra-dirs would be taken as one of its dirs
./train.sh \
    --epochs 25 --patience 8 \
    --label-cap 5000 \
    --noise-dirs \
        "$TRAINING_DIR/noise" \
        "$TRAINING_DIR/auto-noise" \
        /data/audio-data/other-datasets/noise-dataset/ambient-noise/ \
        /data/audio-data/other-datasets/noise-dataset/esc-50-noise/ \
    --extra-dirs \
        /data/audio-data/other-datasets/animal-dataset/animal-sounds/ \
        /data/audio-data/other-datasets/animal-dataset/esc-50-animal/ \
        "$XENO_OUT/training-data" \
    --run-name $NAME &> logs/$NAME.txt

python3 predicttracks.py /home/cp/cacophony/cptv-download/summit-road/ \
    --model $CHECKPOINTS/$NAME/$NAME.keras --name $NAME
