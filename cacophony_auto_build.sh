#!/usr/bin/env bash
# Auto tag our own recordings where BirdNET and spectv14Cap5000Xenov4 agree and
# build them as an extra training dataset, no training. See CacophonyTagging.md.
# As cacophony_auto_tag.sh but with no geo filter, and BirdNET's related species
# agree through auto_tagger's BIRDNET_ALIASES e.g. Eurasian Bittern for ausbit1.
# Birds in auto_tagger's BIRDNET_ONLY (kereru) need only BirdNET while the model
# has no label for them.
# BirdNET is redone where it was run with a geo list, the model's results only if
# they're from other weights.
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

echo "$(date '+%F %T') Done, train with --extra-dirs" \
    "/data2/audio-training/audio-training/cacophony-auto/training-data"
