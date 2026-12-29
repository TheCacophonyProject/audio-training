#!/usr/bin/env bash
# Download ESC-50 and UrbanSound8K and build them as one extra training dataset
# of noise, animal, rooster, insect and human sounds, and build the Kaggle animal
# sounds, already in $ANIMAL_DIR/<label>/*.wav, as another. See
# OtherDatasetsTagging.md.
#   ./other_data.sh [--skip-download] [--skip-predictions]
#   1 soundata_download.py  both datasets (6.6GB) and a metadata .txt with the
#                           label of each clip. Ones already there are only checked
#   2 addtracks.py          signals, loudness and BirdNET, no other models.
#                           Clips already done are skipped
#   3 build.py              noise samples go to training-data/noise, those
#                           BirdNET hears a bird in are dropped
#   4 animal sounds         addtracks.py without models makes the tracks,
#                           label_folders.py tags them with their folder's name,
#                           addtracks.py adds the loudness of tracks that made,
#                           then build.py
# then train with $OTHER_OUT/training-data and $ANIMAL_OUT/training-data in
# train.sh's --extra-dirs and $OTHER_OUT/training-data/noise in its --noise-dirs,
# in place of the old esc-50-animal, animal-sounds and esc-50-noise.
# --skip-download leaves out 1, --skip-predictions leaves out all but the builds,
# to rebuild from the saved tracks, tags and BirdNET results.
# ANIMAL_DIR= ./other_data.sh  without the animal sounds
# DATASETS=esc50 ./other_data.sh  for just one, the build uses all in $OTHER_DIR
# NOISE_CONF is how sure BirdNET has to be of a bird to drop a noise sample.
# Needs: pip install soundata "librosa>=0.10,<1.0" "birdnet[pt]"
# Run on cp with nothing else training.
set -euo pipefail
cd "$(dirname "$0")"

OTHER_DIR=${OTHER_DIR:-/data/audio-data/other-datasets/soundata}
OTHER_OUT=${OTHER_OUT:-/data2/audio-training/audio-training/other-datasets}
# - not :- so it can be set empty to leave them out
ANIMAL_DIR=${ANIMAL_DIR-/data/audio-data/animal-sounds/Animal-Soundprepros}
ANIMAL_OUT=${ANIMAL_OUT:-/data2/audio-training/audio-training/animal-sounds}
DATASETS=${DATASETS:-esc50 urbansound8k}
NOISE_CONF=${NOISE_CONF:-0.3}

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
    echo "New clips need predictions, use --skip-download with --skip-predictions" >&2
    exit 1
fi

# the steps take a long time, check everything is there first
modules=()
[[ -n "$DOWNLOAD" ]] && modules+=(soundata)
[[ -n "$PREDICTIONS" ]] && modules+=(birdnet)
for m in "${modules[@]}"; do
    if ! python3 -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('$m') is None)"; then
        echo "Python has no $m, see the pip install at the top of $0" >&2
        exit 1
    fi
done
if [[ -z "$DOWNLOAD" && ! -d "$OTHER_DIR" ]]; then
    echo "No $OTHER_DIR, run without --skip-download" >&2
    exit 1
fi
if [[ -n "$ANIMAL_DIR" && ! -d "$ANIMAL_DIR" ]]; then
    echo "No $ANIMAL_DIR, set ANIMAL_DIR to where the animal sounds are or to nothing to leave them out" >&2
    exit 1
fi
mkdir -p logs

if [[ -n "$DOWNLOAD" ]]; then
    echo "$(date '+%F %T') downloading $DATASETS into $OTHER_DIR, log logs/other-download.txt"
    # shellcheck disable=SC2086 # one argument per dataset
    python3 scripts/soundata_download.py "$OTHER_DIR" --datasets $DATASETS \
        &> logs/other-download.txt
fi

if [[ -n "$PREDICTIONS" ]]; then
    # not the cacophony model, it may have been trained with these clips as noise
    echo "$(date '+%F %T') addtracks with BirdNET, log logs/other-addtracks.txt"
    python3 addtracks.py "$OTHER_DIR" --no-perch --no-cacophony \
        &> logs/other-addtracks.txt
    # it carries on past recordings it can't do. Noise clips without BirdNET
    # results are kept unchecked
    echo "$(date '+%F %T') addtracks failures: $(grep -ciE ' (failed on|could not load) ' logs/other-addtracks.txt || true)"
fi

# --no-filter: the bird filter is for our own bird recordings, noise samples are
# still checked for birds. "Error loading" a readme or requirements.txt that
# came with a dataset is harmless
echo "$(date '+%F %T') build into $OTHER_OUT, log logs/other-build.txt"
python3 build.py -d "$OTHER_DIR" --no-filter --noise-birdnet-conf "$NOISE_CONF" \
    "$OTHER_OUT" &> logs/other-build.txt
grep -E "Noise check|noise only samples" logs/other-build.txt | sed 's/.*INFO */  /' || true

if [[ -n "$ANIMAL_DIR" ]]; then
    if [[ -n "$PREDICTIONS" ]]; then
        # no BirdNET, only noise samples are checked for birds
        echo "$(date '+%F %T') animal sounds tracks and labels, log logs/animal-addtracks.txt"
        python3 addtracks.py "$ANIMAL_DIR" --no-birdnet --no-perch --no-cacophony \
            &> logs/animal-addtracks.txt
        python3 scripts/label_folders.py "$ANIMAL_DIR" 2>&1 |
            tee -a logs/animal-addtracks.txt | sed 's/.*INFO */  /'
        python3 addtracks.py "$ANIMAL_DIR" --no-birdnet --no-perch --no-cacophony \
            &>> logs/animal-addtracks.txt
    fi
    echo "$(date '+%F %T') build into $ANIMAL_OUT, log logs/animal-build.txt"
    python3 build.py -d "$ANIMAL_DIR" --no-filter "$ANIMAL_OUT" &> logs/animal-build.txt
fi

echo "$(date '+%F %T') Done, train with --extra-dirs $OTHER_OUT/training-data" \
    ${ANIMAL_DIR:+"$ANIMAL_OUT/training-data"} \
    "and --noise-dirs $OTHER_OUT/training-data/noise"
