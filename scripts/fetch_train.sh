#!/usr/bin/env bash
# Copies what's needed to compare a train run on cp with the others, run here:
#   confusions and metadata.txt  -> $DEST/<model>/
#   the training log             -> this repo's root
#   the summit-road comparison   -> this repo's root, if cap_birdnet_csv.py has
#                                   made it (in the model's birdnet-comparisons
#                                   dir or the repo root on cp)
# A file that isn't there is reported and skipped.
#
#   scripts/fetch_train.sh spectv14Cap5000Xenov4Autov3Hinted
# DRY=1 prints the scp commands without running them.
set -uo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <model name>" >&2
    exit 1
fi
MODEL=$1
HOST=${HOST:-cp}
REMOTE=${REMOTE:-/home/cp/cacophony/audio-training}
DEST=${DEST:-/home/gp/cacophony/classifier-data/audio-training/2026/v14}
REPO=$(cd "$(dirname "$0")/.." && pwd)
CKPT=$REMOTE/train/checkpoints/$MODEL

failed=()
fetch() {
    # fetch <remote path or glob> <local dir>
    if [[ -n "${DRY:-}" ]]; then
        echo scp "$HOST:$1" "$2/"
        return 0
    fi
    if scp -q "$HOST:$1" "$2/"; then
        echo "copied $1"
        return 0
    fi
    return 1
}

[[ -n "${DRY:-}" ]] || mkdir -p "$DEST/$MODEL"
# val_pr_auc, or val_loss as they were called before (the same weights)
fetch "$CKPT/*confusion-val_*" "$DEST/$MODEL" || failed+=("confusions")
fetch "$CKPT/metadata.txt" "$DEST/$MODEL" || failed+=("metadata.txt")
fetch "$REMOTE/logs/$MODEL.txt" "$REPO" || failed+=("training log")
fetch "$CKPT/birdnet-comparisons/$MODEL-birdnet-tracks.csv" "$REPO" \
    || fetch "$REMOTE/$MODEL-birdnet-tracks.csv" "$REPO" \
    || failed+=("summit-road csv (run scripts/cap_birdnet_csv.py on cp first)")

if [[ ${#failed[@]} -gt 0 ]]; then
    printf 'not copied: %s\n' "${failed[@]}"
    exit 1
fi
