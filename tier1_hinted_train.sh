#!/usr/bin/env bash
# One off: tier1 from hints rather than confirmed-tracks, then train two
# models on the same build to see what made spectv14Cap5000Xenov4Autov3Hinted
# worse than spectv14Cap5000Xenov4Autov3 on tier1.
#   1 auto_tagger.py   --hinted: each bird people tagged on a clip put on its
#                      most likely 3s window, BirdNET's else the model's, and on
#                      every other window BirdNET (>= 0.5) or the model (>= its
#                      threshold) finds it in, as new tracks ("source":
#                      "auto_tagger", each tag's "from" both, birdnet or
#                      cacophony). The clip's own track gets "source": "tier1".
#                      Birds nothing places are soft ("confirmed": false). It
#                      replaces the hint tracks of the last run. BirdNET and the
#                      model's predictions are from the last run's addtracks.py
#   2 build.py         tier1 from only those window tracks into tier1-hinted
#                      (replacing the last build), with the tier1 build's split
#                      so validation and test hold the same recordings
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
THRESHOLDS=train/checkpoints/$MODEL/confusion-val_loss-thresholds-matches.npz

for f in "train/checkpoints/$MODEL/$MODEL.keras" \
    "train/checkpoints/$OLD_HINTED/$OLD_HINTED.keras" "$THRESHOLDS" "$TIER1_SPLIT"; do
    if [[ ! -f "$f" ]]; then
        echo "No $f" >&2
        exit 1
    fi
done
mkdir -p logs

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
    python3 audiomodel.py --confusion confusion -w val_loss \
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
