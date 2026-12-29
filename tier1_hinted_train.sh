#!/usr/bin/env bash
# One off: tier1 from hints rather than confirmed-tracks, then train two
# models on the same build to see what made spectv14Cap5000Xenov4Autov3Hinted
# worse than spectv14Cap5000Xenov4Autov3 on tier1.
#   ./tier1_hinted_train.sh [--add-predictions <model name>]
#   0 addtracks.py     only with --add-predictions: that model's (from
#                      train/checkpoints) and BirdNET's predictions on every
#                      tier1 track, 3s windows 1s apart. The model's replace all
#                      earlier cacophony predictions, BirdNET is only redone
#                      where it was run with other settings. Step 1 then uses
#                      that model's thresholds
#   1 auto_tagger.py   --hinted: each bird people tagged on a clip put on its
#                      most likely 3s window, BirdNET's else the model's, and on
#                      every other window BirdNET (>= 0.5) or the model (>= its
#                      threshold) finds it in, as new tracks ("source":
#                      "auto_tagger", each tag's "from" both, birdnet or
#                      cacophony). The clip's own track gets "source": "tier1".
#                      Birds nothing places are soft ("confirmed": false). It
#                      replaces the hint tracks of the last run. Without
#                      --add-predictions BirdNET and the model's predictions are
#                      the ones already in the metadata, which should be
#                      spectv14Cap5000Xenov4Autov3's as its thresholds are used
#   2 build.py         tier1 fotherrom only those window tracks into tier1-hinted
#                      (replacing the last build), with the tier1 build's split
#                      so its recordings stay in the same set, ones it didn't
#                      have are split randomly
#   3 train.sh x2      as spectv14Cap5000Xenov4Autov3 was (cacophony-auto as an
#                      extra dir) with tier1-hinted as the second dataset:
#                        spectv15All     every label
#                        spectv15Birdnet --label-sources birdnet,both, samples
#                                         with a label only the model gave are
#                                         left out of train and validation
#   4 audiomodel.py    --confusion: Autov3 and Hinted on the new tier1-hinted
#                      test, so all four models are scored on the same samples
#                      (into confusions/<model>/)
#   5 predicttracks.py summit-road, for both new models, then
#     cap_birdnet_csv.py their comparison with BirdNET
# Run on cp with nothing else training.
set -euo pipefail
cd "$(dirname "$0")"

TIER1=/data2/audio-training/tier1
MODEL=spectv14Cap5000Xenov4Autov3
OLD_HINTED=spectv14Cap5000Xenov4Autov3Hinted
TIER1_SPLIT=/data2/audio-training/audio-training/tier1/training-data/training-split.json
TIER1_OUT=/data2/audio-training/audio-training/tier1-hinted
CACOPHONY=/data2/audio-training/audio-training/training-data/

usage() {
    echo "Usage: $0 [--add-predictions <model name in train/checkpoints>]" >&2
    exit 1
}
PREDICT_MODEL=
while [[ $# -gt 0 ]]; do
    case $1 in
        --add-predictions)
            [[ $# -ge 2 && -n "$2" && "$2" != -* ]] || usage
            PREDICT_MODEL=$2
            shift 2
            ;;
        *) usage ;;
    esac
done
# of the model whose predictions are in the tier1 metadata. Tuned with its
# val_pr_auc weights
# shellcheck source=scripts/model_thresholds.sh
source scripts/model_thresholds.sh
THRESHOLDS=$(thresholds_file "train/checkpoints/${PREDICT_MODEL:-$MODEL}")

needed=("train/checkpoints/$MODEL/$MODEL.keras"
    "train/checkpoints/$OLD_HINTED/$OLD_HINTED.keras" "$THRESHOLDS" "$TIER1_SPLIT")
if [[ -n "$PREDICT_MODEL" ]]; then
    PREDICT_DIR=train/checkpoints/$PREDICT_MODEL
    needed+=("$PREDICT_DIR/$PREDICT_MODEL.keras" "$PREDICT_DIR/val_pr_auc.weights.h5"
        "$PREDICT_DIR/metadata.txt")
fi
for f in "${needed[@]}"; do
    if [[ ! -f "$f" ]]; then
        echo "No $f" >&2
        exit 1
    fi
done
mkdir -p logs

if [[ -n "$PREDICT_MODEL" ]]; then
    # the last run's hint tracks out first, so they aren't predicted on too
    echo "$(date '+%F %T') removing old hint tracks, log logs/tier1-hint-restore.txt"
    python3 scripts/auto_tagger.py "$TIER1" --hinted --restore-only \
        &> logs/tier1-hint-restore.txt

    # --overwrite: auto_tagger.py uses every cacophony model's results on a
    # track, so earlier models' have to go. --no-geo: the geo list would drop
    # birds it doesn't expect, and the hints already say which birds are there
    echo "$(date '+%F %T') addtracks $PREDICT_MODEL, log logs/tier1-addtracks.txt"
    python3 addtracks.py "$TIER1" \
        --model "$PREDICT_DIR/$PREDICT_MODEL.keras" --weights val_pr_auc.weights.h5 \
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

train() {
    # train <name> [more audiomodel.py options]. --second-dataset-dir and
    # --extra-dirs replace train.sh's, the animal dirs are repeated, --run-name
    # as a name after --extra-dirs would be taken as one of its dirs
    local name=$1
    shift
    echo "$(date '+%F %T') training $name, log logs/$name.txt"
    ./train.sh \
        --epochs 25 --patience 8 \
        --label-cap 5000 \
        --second-dataset-dir "$TIER1_OUT/training-data/" \
        --noise-dirs \
            /data2/audio-training/audio-training/training-data/noise \
            /data2/audio-training/audio-training/training-data/auto-noise \
            /data/audio-data/other-datasets/noise-dataset/ambient-noise/ \
            /data/audio-data/other-datasets/noise-dataset/esc-50-noise/ \
        "$@" \
        --extra-dirs \
            /data/audio-data/other-datasets/animal-dataset/animal-sounds/ \
            /data/audio-data/other-datasets/animal-dataset/esc-50-animal/ \
            /data2/audio-training/audio-training/xenocanto/training-data \
            /data2/audio-training/audio-training/cacophony-auto/training-data \
        --run-name "$name" &> "logs/$name.txt"
}

train spectv15All
train spectv15Birdnet --label-sources birdnet,both

for name in "$MODEL" "$OLD_HINTED"; do
    echo "$(date '+%F %T') $name on the new tier1-hinted test, log logs/confusion-$name-on-hinted.txt"
    python3 audiomodel.py --confusion confusion -w val_pr_auc \
        -d "$CACOPHONY" --second-dataset-dir "$TIER1_OUT/training-data/" \
        "train/checkpoints/$name" \
        &> "logs/confusion-$name-on-hinted.txt"
done

for name in spectv15All spectv15Birdnet; do
    echo "$(date '+%F %T') summit-road predictions $name"
    python3 predicttracks.py /home/cp/cacophony/cptv-download/summit-road/ \
        --model "train/checkpoints/$name/$name.keras" \
        --name "$name"
    # the comparison with BirdNET, into the model's
    # birdnet-comparisons/<name>-birdnet-tracks.csv (scripts/fetch_train.sh)
    echo "$(date '+%F %T') summit-road BirdNET comparison $name"
    python3 scripts/cap_birdnet_csv.py --model "./train/checkpoints/$name/" \
        --dir /home/cp/cacophony/cptv-download/summit-road/
done
