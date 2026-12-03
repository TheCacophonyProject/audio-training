#!/usr/bin/env bash
# From an embed_analyse.sh run of a model, writes confirmed tracks into the
# tier1 and cacophony metadata, builds both with them, then trains.
#   1 best_windows.py          each tag's best probe / knn window, from the
#                              combined probe (combined-probe-tier1-<model
#                              name>.csv). The cacophony probe, which never
#                              trained on tier1, only checks it: where they
#                              disagree is in tier1-disagree-<model name>.csv
#   2 compare_best_windows.py  against each track's best rms window (needs the
#                              tier1 metadata), what step 3 writes from. Also
#                              a report only comparison with the current
#                              confirmed-tracks (--confirmed), before step 3
#                              replaces them, in
#                              tier1-best-windows-vs-confirmed-<model>.csv
#   3 write_best_windows.py    confirmed-tracks, primary_starts,
#                              secondary_starts, probe_starts and knn_starts
#                              into the tier1 metadata, every label unless
#                              FILTER_LABELS=1 (only the model's labels, others'
#                              primaries keep their rms window)
#   4 write_tightened_tracks.py confirmed-tracks into the cacophony metadata,
#                              by the scripts/tighten_tracks.py rules, from the
#                              combined probe (combined-probe-cacophony-<model
#                              name>.csv). The tier1 probe only checks it:
#                              cacophony-disagree-<model name>.csv
#   5 build.py tier1           --best-segment --confirmed-tracks
#   6 build.py cacophony       --confirmed-tracks
#   7 build_auto_noise.py      auto noise records, only when the split is new
#   8 train.sh
#
#   ./confirmed_build_train.sh <model .keras> [train name]
# e.g.
#   ./confirmed_build_train.sh \
#       train/checkpoints/spectv12AutoNoiseClean/spectv12AutoNoiseClean.keras
# trains spectv12AutoNoiseCleanConfirmed by default.
#
# Paths can be overridden with environment variables as in build_datasets.sh,
# BUILD_ARGS go to both builds, WRITE_ARGS to write_best_windows.py e.g.
# WRITE_ARGS="--exempt tomtit1,comred" (default none), TIGHTEN_ARGS to
# write_tightened_tracks.py e.g. TIGHTEN_ARGS="--keep-labels comred nezpig2".
# AUTO_NOISE_DIRS (default the cacophony dir and /data/audio-data/cacophony-noise/)
# and AUTO_NOISE_ARGS (default "--per-recording 1 --birdnet-conf 0.05") go to
# build_auto_noise.py, e.g. AUTO_NOISE_ARGS="--per-recording 1
# --birdnet-conf 0.05 --signal-check".
# The cacophony build reuses the last build's split (CACOPHONY_SPLIT_FILE,
# default its training-data/training-split.json, copied to LOG_DIR before the
# build replaces it) so recordings stay in the same set and the test set is
# the same between models. New recordings join their site's set, new sites are
# split randomly. The auto noise records follow that split so aren't rebuilt,
# unless there was no split file (a fresh split), no auto noise records yet or
# REBUILD_AUTO_NOISE=1 (e.g. after downloading new sites).
# CACOPHONY_SPLIT_FILE="" makes a fresh split, and rebuilds the auto noise.
# WRITE_DRY_RUN=1 stops after counting what steps 3 and 4 would write. Each
# task writes its output to its own .txt file in LOG_DIR. Back up the tier1
# and cacophony metadata before running, steps 3 and 4 edit it in place
# (re-running replaces what they wrote).
set -euo pipefail

cd "$(dirname "$0")"

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 <model .keras> [train name]" >&2
    exit 1
fi
MODEL=$1
NAME=$(basename "$MODEL" .keras)
TRAIN_NAME=${2:-${NAME}Confirmed}
MODEL_META=$(dirname "$MODEL")/metadata.txt
FILTER_LABELS=${FILTER_LABELS:-}
if [[ -n "$FILTER_LABELS" && ! -f "$MODEL_META" ]]; then
    echo "No $MODEL_META to read the model's labels from" >&2
    exit 1
fi

# audio and metadata .txt files
TIER1_DIR=${TIER1_DIR:-/data2/audio-training/tier1}
CACOPHONY_DIR=${CACOPHONY_DIR:-/data/audio-data/audio-rec}
# perch flags from build_datasets.sh, not remade here
TIER1_FLAGS=${TIER1_FLAGS:-/data2/audio-training/perchembeddings/perch-flags.csv}
CACOPHONY_FLAGS=${CACOPHONY_FLAGS:-/data2/audio-training/perchembeddings-cacophony/perch-flags.csv}
# build.py writes training-data/ in these
TIER1_OUT=${TIER1_OUT:-/data2/audio-training/audio-training/tier1}
CACOPHONY_OUT=${CACOPHONY_OUT:-/data2/audio-training/audio-training}
BUILD_ARGS=${BUILD_ARGS:-}
WRITE_ARGS=${WRITE_ARGS:-}
TIGHTEN_ARGS=${TIGHTEN_ARGS:-}
# metadata dirs build_auto_noise.py reads, the build's and the noise download
AUTO_NOISE_DIRS=${AUTO_NOISE_DIRS:-"$CACOPHONY_DIR /data/audio-data/cacophony-noise/"}
AUTO_NOISE_ARGS=${AUTO_NOISE_ARGS:-"--per-recording 1 --birdnet-conf 0.05"}
# probe_auto_noise.sh's scores, auto noise samples the probe says have a bird
# or an insect are dropped (thresholds --probe-bird / --probe-insect in
# AUTO_NOISE_ARGS, default 0.2 / 0.15), empty to not filter on the probe
AUTO_NOISE_PROBE_CSV=${AUTO_NOISE_PROBE_CSV:-}
# ${..-} so CACOPHONY_SPLIT_FILE="" asks for a fresh split
CACOPHONY_SPLIT_FILE=${CACOPHONY_SPLIT_FILE-$CACOPHONY_OUT/training-data/training-split.json}
REBUILD_AUTO_NOISE=${REBUILD_AUTO_NOISE:-}
WRITE_DRY_RUN=${WRITE_DRY_RUN:-}
# weights to start training from, default none (an imagenet base model)
TRAIN_WEIGHTS=${TRAIN_WEIGHTS:-}

# from embed_analyse.sh, the combined probe decides, the probe that never
# trained on the dataset is only compared with it
PROBE_CSV=combined-probe-tier1-$NAME.csv
CACOPHONY_PROBE_CSV=combined-probe-cacophony-$NAME.csv
TIER1_CHECK_CSV=tier1-probe-$NAME.csv
CACOPHONY_CHECK_CSV=cacophony-flags-tier1-probe-$NAME.csv
TIER1_DISAGREE_CSV=tier1-disagree-$NAME.csv
CACOPHONY_DISAGREE_CSV=cacophony-disagree-$NAME.csv
BEST_CSV=tier1-best-windows-$NAME.csv
COMPARE_CSV=tier1-best-windows-vs-rms-$NAME.csv
# report only, how the new windows differ from the confirmed-tracks there now
VS_CONFIRMED_CSV=tier1-best-windows-vs-confirmed-$NAME.csv
for f in "$PROBE_CSV" "$CACOPHONY_PROBE_CSV" "$TIER1_FLAGS" "$CACOPHONY_FLAGS" \
    ${TRAIN_WEIGHTS:+"$TRAIN_WEIGHTS"}; do
    if [[ ! -f "$f" ]]; then
        echo "No $f" >&2
        exit 1
    fi
done

LOG_DIR=${LOG_DIR:-logs/confirmed-build-train-$(date '+%Y%m%d-%H%M%S')}
mkdir -p "$LOG_DIR"
echo "Logs in $LOG_DIR"

run() {
    # run a task with its output in $LOG_DIR/<name>.txt, stop if it fails
    local name=$1 description=$2
    shift 2
    local log=$LOG_DIR/$name.txt
    echo "==== $(date '+%F %T') $description, log $log"
    if ! "$@" &> "$log"; then
        echo "FAILED $name, last lines of $log:"
        tail -n 20 "$log"
        exit 1
    fi
}

LABEL_ARGS=()
if [[ -n "$FILTER_LABELS" ]]; then
    # only the model's labels get confirmed windows
    LABELS=$LOG_DIR/labels.txt
    python3 -c '
import json, sys
print("\n".join(json.load(open(sys.argv[1]))["labels"]))
' "$MODEL_META" > "$LABELS"
    echo "$(wc -l < "$LABELS") labels from $MODEL_META in $LABELS"
    LABEL_ARGS=(--labels "$LABELS")
fi

TIER1_CHECK_ARGS=()
if [[ -f "$TIER1_CHECK_CSV" ]]; then
    TIER1_CHECK_ARGS=(--check-csv "$TIER1_CHECK_CSV" --disagree-out "$TIER1_DISAGREE_CSV")
else
    echo "No $TIER1_CHECK_CSV, the tier1 windows aren't checked"
fi
run best-windows "Best windows of $PROBE_CSV into $BEST_CSV" \
    python3 best_windows.py "$PROBE_CSV" --out "$BEST_CSV" "${TIER1_CHECK_ARGS[@]}"
run compare "Comparing $BEST_CSV with the best rms windows into $COMPARE_CSV" \
    python3 compare_best_windows.py "$BEST_CSV" --out "$COMPARE_CSV"
# before write_best_windows.py replaces them, nothing reads this csv
run compare-confirmed "Report: comparing $BEST_CSV with the current confirmed-tracks into $VS_CONFIRMED_CSV" \
    python3 compare_best_windows.py "$BEST_CSV" --out "$VS_CONFIRMED_CSV" --confirmed
# shellcheck disable=SC2086 # WRITE_ARGS is split into arguments on purpose
run write-dry-run "Counting what would be written to $TIER1_DIR" \
    python3 write_best_windows.py "$COMPARE_CSV" "${LABEL_ARGS[@]}" --dry-run \
    $WRITE_ARGS
# the disagreements are written by the dry run, the write makes the same ones
CACOPHONY_CHECK_ARGS=()
if [[ -f "$CACOPHONY_CHECK_CSV" ]]; then
    CACOPHONY_CHECK_ARGS=(--check-flags "$CACOPHONY_CHECK_CSV"
        --disagree-out "$CACOPHONY_DISAGREE_CSV")
else
    echo "No $CACOPHONY_CHECK_CSV, the cacophony windows aren't checked"
fi
# shellcheck disable=SC2086 # TIGHTEN_ARGS is split into arguments on purpose
run tighten-dry-run "Counting what would be written to $CACOPHONY_DIR" \
    python3 write_tightened_tracks.py "$CACOPHONY_PROBE_CSV" --dry-run \
    "${CACOPHONY_CHECK_ARGS[@]}" $TIGHTEN_ARGS
if [[ -n "$WRITE_DRY_RUN" ]]; then
    echo "==== WRITE_DRY_RUN set, stopping, counts in $LOG_DIR/write-dry-run.txt" \
        "and $LOG_DIR/tighten-dry-run.txt"
    exit 0
fi
# shellcheck disable=SC2086
run write "Writing confirmed tracks into $TIER1_DIR" \
    python3 write_best_windows.py "$COMPARE_CSV" "${LABEL_ARGS[@]}" $WRITE_ARGS
# shellcheck disable=SC2086
run tighten "Writing tightened confirmed tracks into $CACOPHONY_DIR" \
    python3 write_tightened_tracks.py "$CACOPHONY_PROBE_CSV" $TIGHTEN_ARGS

# shellcheck disable=SC2086 # BUILD_ARGS is split into arguments on purpose
run tier1-build "Building tier1 with confirmed tracks into $TIER1_OUT" \
    python3 build.py -d "$TIER1_DIR" --best-segment --confirmed-tracks \
    --perch-flags "$TIER1_FLAGS" $BUILD_ARGS "$TIER1_OUT"
# the last build's split, copied as the build writes a new training-split.json
# over it
SPLIT_ARGS=()
if [[ -n "$CACOPHONY_SPLIT_FILE" && -f "$CACOPHONY_SPLIT_FILE" ]]; then
    cp "$CACOPHONY_SPLIT_FILE" "$LOG_DIR/cacophony-split-before.json"
    SPLIT_ARGS=(--split-file "$LOG_DIR/cacophony-split-before.json")
    echo "Reusing the cacophony split $CACOPHONY_SPLIT_FILE" \
        "(copied to $LOG_DIR/cacophony-split-before.json)"
else
    echo "No cacophony split file, making a fresh split and rebuilding auto noise"
    REBUILD_AUTO_NOISE=1
fi
AUTO_NOISE_OUT=$CACOPHONY_OUT/training-data/auto-noise
if ! compgen -G "$AUTO_NOISE_OUT/train/*.tfrecord" > /dev/null; then
    echo "No auto noise records in $AUTO_NOISE_OUT/train, they'll be built"
    REBUILD_AUTO_NOISE=1
fi

# noise only samples go to training-data/noise/<split>, train's --noise-dirs
# uses it
# shellcheck disable=SC2086
run cacophony-build "Building cacophony with confirmed tracks into $CACOPHONY_OUT" \
    python3 build.py -d "$CACOPHONY_DIR" --confirmed-tracks \
    --perch-flags "$CACOPHONY_FLAGS" "${SPLIT_ARGS[@]}" $BUILD_ARGS "$CACOPHONY_OUT"
if [[ -n "$REBUILD_AUTO_NOISE" ]]; then
    # auto noise follows the split (no noise from a validation / test site in
    # train), a new split needs new records
    # shellcheck disable=SC2086 # AUTO_NOISE_DIRS and AUTO_NOISE_ARGS are split on purpose
    run auto-noise "Building auto noise for the split into $AUTO_NOISE_OUT" \
        python3 scripts/build_auto_noise.py "$CACOPHONY_OUT/training-data" \
        -d $AUTO_NOISE_DIRS $AUTO_NOISE_ARGS \
        ${AUTO_NOISE_PROBE_CSV:+--probe-csv "$AUTO_NOISE_PROBE_CSV"}
else
    echo "==== Same cacophony split, keeping the auto noise records in $AUTO_NOISE_OUT" \
        "(REBUILD_AUTO_NOISE=1 to rebuild)"
fi

TRAIN_LOG=logs/$TRAIN_NAME.txt
echo "==== $(date '+%F %T') Training $TRAIN_NAME, log $TRAIN_LOG"
WEIGHT_ARGS=()
if [[ -n "$TRAIN_WEIGHTS" ]]; then
    WEIGHT_ARGS=(-w "$TRAIN_WEIGHTS")
fi
./train.sh "${WEIGHT_ARGS[@]}" --lr 1e-4 \
    --epochs 25 --patience 5 "$TRAIN_NAME" \
    --bird-mix-prob 0.5 --mixup-mode union-fixed --mixup-db-range -12 -6 \
    --noise-bank --noise-share --backup --add-noise-label --auto-noise-fraction 0.3 \
    --no-mix-labels kokako3 morepo2 \
    --drop-tracks "$PWD/tier1-drop-b-tomtit-morepork.txt" \
    --noise-dirs \
        /data2/audio-training/audio-training/training-data/noise \
        /data2/audio-training/audio-training/training-data/auto-noise \
        /data/audio-data/other-datasets/noise-dataset/ambient-noise/ \
        /data/audio-data/other-datasets/noise-dataset/esc-50-noise/ \
    &> "$TRAIN_LOG"

echo "==== $(date '+%F %T') Done, logs in $LOG_DIR and $TRAIN_LOG"
