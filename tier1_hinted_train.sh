#!/usr/bin/env bash
# One off: tier1 from hints rather than confirmed-tracks, then train.
#   1 addtracks.py     BirdNET (3s windows 1s apart) and spectv14Cap5000Xenov4Autov3
#                      predictions on every tier1 track
#   2 auto_tagger.py   --hinted: each bird people tagged on a clip put on its
#                      most likely 3s window, BirdNET's else the model's, as new
#                      tracks ("source": "auto_tagger"). The clip's own track
#                      gets "source": "tier1". Birds neither places are soft
#                      labels ("confirmed": false)
#   3 build.py         tier1 from only those window tracks into tier1-hinted,
#                      with the tier1 build's split so validation and test hold
#                      the same recordings
#   4 train.sh         as spectv14Cap5000Xenov4Autov3 was (cacophony-auto as an
#                      extra dir) with tier1-hinted as the second dataset
#   5 predicttracks.py summit-road
# auto_tagger.py edits the tier1 metadata in place (a re-run replaces what it
# wrote), addtracks.py adds its results to it. Run on cp with nothing else
# training.
set -euo pipefail
cd "$(dirname "$0")"

TIER1=/data2/audio-training/tier1
MODEL=spectv14Cap5000Xenov4Autov3
TIER1_SPLIT=/data2/audio-training/audio-training/tier1/training-data/training-split.json
TIER1_OUT=/data2/audio-training/audio-training/tier1-hinted
NAME=spectv14Cap5000Xenov4Autov3Hinted

for f in "train/checkpoints/$MODEL/$MODEL.keras" "$TIER1_SPLIT"; do
    if [[ ! -f "$f" ]]; then
        echo "No $f" >&2
        exit 1
    fi
done
mkdir -p logs

# the window tracks of an earlier run out first, so addtracks doesn't predict
# on them
echo "$(date '+%F %T') removing earlier hinted tracks, log logs/tier1-hint-restore.txt"
python3 scripts/auto_tagger.py "$TIER1" --hinted --restore-only \
    &> logs/tier1-hint-restore.txt

# --overwrite redoes the model's predictions with this model, --redo-birdnet
# BirdNET's run with other window spacing (tier1's are 0-3 and 3-5). --no-geo:
# BirdNET keeps every species, the geo list would drop ones it doesn't expect
# from windows where it finds one it does, and the hints say which bird it is
echo "$(date '+%F %T') addtracks $TIER1, log logs/tier1-addtracks.txt"
python3 addtracks.py "$TIER1" \
    --model "train/checkpoints/$MODEL/$MODEL.keras" --weights val_loss.weights.h5 \
    --overwrite \
    --birdnet-overlap 2 --redo-birdnet \
    --no-geo \
    --no-perch \
    &> logs/tier1-addtracks.txt

echo "$(date '+%F %T') auto_tagger --hinted, log logs/tier1-hinted.txt"
python3 scripts/auto_tagger.py "$TIER1" --hinted &> logs/tier1-hinted.txt

# --no-filter: BirdNET or the model already placed every window, without perch
# results the bird filter would drop the model's where BirdNET hears no bird
echo "$(date '+%F %T') build into $TIER1_OUT, log logs/tier1-hinted-build.txt"
python3 build.py -d "$TIER1" --auto-tags only --skip-track-sources tier1 --no-filter \
    --split-file "$TIER1_SPLIT" \
    "$TIER1_OUT" \
    &> logs/tier1-hinted-build.txt

# --second-dataset-dir and --extra-dirs replace train.sh's, the animal dirs are
# repeated, --run-name as a name after --extra-dirs would be taken as one of
# its dirs
echo "$(date '+%F %T') training $NAME, log logs/$NAME.txt"
./train.sh \
    --epochs 25 --patience 8 \
    --label-cap 5000 \
    --second-dataset-dir "$TIER1_OUT/training-data/" \
    --noise-dirs \
        /data2/audio-training/audio-training/training-data/noise \
        /data2/audio-training/audio-training/training-data/auto-noise \
        /data/audio-data/other-datasets/noise-dataset/ambient-noise/ \
        /data/audio-data/other-datasets/noise-dataset/esc-50-noise/ \
    --extra-dirs \
        /data/audio-data/other-datasets/animal-dataset/animal-sounds/ \
        /data/audio-data/other-datasets/animal-dataset/esc-50-animal/ \
        /data2/audio-training/audio-training/xenocanto/training-data \
        /data2/audio-training/audio-training/cacophony-auto/training-data \
    --run-name "$NAME" &> "logs/$NAME.txt"

echo "$(date '+%F %T') summit-road predictions"
python3 predicttracks.py /home/cp/cacophony/cptv-download/summit-road/ \
    --model "train/checkpoints/$NAME/$NAME.keras" \
    --name "$NAME"
