#!/usr/bin/env bash
# One off: redo the auto tags (no geo filter, BirdNET's related species agree
# through auto_tagger's BIRDNET_ALIASES e.g. Eurasian Bittern for ausbit1) and
# build of cacophony_auto_tag.sh, then train as spectv14Cap5000Xenov4 was with
# the auto tagged build as another extra dir. BirdNET is redone with no geo
# list, the model's results only if they're from other weights.
# Run on cp with nothing else training.
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck source=scripts/model_thresholds.sh
source scripts/model_thresholds.sh

# locations from the database for metadata with lat == lng, their geo lists
# (birdnet_geo) are removed
# python3 /home/cp/cacophony/cptv-download/fix-locations.py /data/audio-data/audio-rec \
#     &> logs/fix-locations.txt

# the earlier run's window tracks out first, so BirdNET isn't redone on them
python3 scripts/auto_tagger.py /data/audio-data/audio-rec --agreed-windows --restore-only \
    &> logs/cacophony-auto-restore.txt

# BirdNET again with no geo list: with one, species it doesn't expect were
# dropped from windows where it found one it does, e.g. Norfolk's song thrush
# and gerygone. --redo-birdnet redoes tracks done with the geo list (or other
# window spacing). The model's results are kept if they're from its val_pr_auc
# weights, which its thresholds are tuned with, others are redone
python3 addtracks.py /data/audio-data/audio-rec \
    --model train/checkpoints/spectv14Cap5000Xenov4/spectv14Cap5000Xenov4.keras \
    --weights val_pr_auc.weights.h5 \
    --birdnet-overlap 2 --redo-birdnet \
    --no-geo \
    --no-perch \
    &> logs/cacophony-addtracks-no-geo.txt

# --no-geo: the geo model doesn't know Norfolk's own birds (whistler,
# gerygone, robin...) or ones brought there (song thrush, rosella), and main
# tags need our model to agree anyway
python3 scripts/auto_tagger.py /data/audio-data/audio-rec --agreed-windows --no-geo \
    --thresholds "$(thresholds_file train/checkpoints/spectv14Cap5000Xenov4)" \
    &> logs/cacophony-auto-tags.txt

python3 build.py -d /data/audio-data/audio-rec --auto-tags only \
    --held-out-split /data2/audio-training/audio-training/training-data/training-split.json \
    /data2/audio-training/audio-training/cacophony-auto \
    &> logs/cacophony-auto-build.txt

# --extra-dirs replaces train.sh's so the animal dirs are repeated, --run-name
# as a name after --extra-dirs would be taken as one of its dirs
./train.sh \
    --epochs 25 --patience 8 \
    --label-cap 5000 \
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
    --run-name spectv14Cap5000Xenov4Autov3 &> logs/spectv14Cap5000Xenov4Autov3.txt

python3 predicttracks.py /home/cp/cacophony/cptv-download/summit-road/ \
    --model train/checkpoints/spectv14Cap5000Xenov4Autov3/spectv14Cap5000Xenov4Autov3.keras \
    --name spectv14Cap5000Xenov4Autov3
