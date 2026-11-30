#!/usr/bin/env bash
# Cacophony model embeddings of every human tagged cacophony track and of tier1
# in 3s windows with 1s overlap, then three probes (a logistic regression per
# label on the embeddings, perchembed --analyse) so each dataset is checked by a
# probe that never trained on it, and one that knows both:
#   cacophony probe  trained on the cacophony windows, scores them out of fold
#                    (doubtful labels) and scores tier1 (where in each clip each
#                    bird is, what confirmed_build_train.sh reads)
#   tier1 probe      trained on tier1 windows in confirmed-tracks only (a tier1
#                    tag is for the whole clip), scores them out of fold grouped
#                    by plot and scores the cacophony windows
#   combined probe   trained on both, scores every window of both out of fold
# Windows of the cacophony data are trained on only where its confirmed-tracks
# cover them unless CONFIRMED_CACOPHONY=0 (needed before it has any). The tier1
# and combined probes need confirmed-tracks in the tier1 metadata
# (write_best_windows.py), without any the tier1 probe is skipped.
#   ./embed_analyse.sh <model .keras> [cacophony meta dir] [tier1 meta dir]
# e.g. ./embed_analyse.sh train/checkpoints/spectv12AutoNoiseClean/spectv12AutoNoiseClean.keras
# Writes, for <model name>:
#   cacophony-embeddings/<model name>/{cacophony,tier1}  embedding shards
#   cacophony-embeddings/<model name>/probe-{cacophony,tier1,combined}.joblib
#   cacophony-flags-<model name>.csv       cacophony probe, cacophony out of fold
#   tier1-probe-<model name>.csv           cacophony probe on tier1, a row per
#                                          window, probe_labels are the labels
#                                          over their thresholds
#   tier1-flags-tier1-probe-<model name>.csv     tier1 probe, tier1 out of fold
#   cacophony-flags-tier1-probe-<model name>.csv tier1 probe on cacophony
#   combined-probe-{cacophony,tier1}-<model name>.csv  combined probe, both
#                                          out of fold, a csv per dataset
# trained_on / train_label in each say which windows a probe trained on. The
# model's window predictions are also saved in each track's metadata under
# <model name>-val_pr_auc. Re-running resumes the embedding.
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# -lt 1 || $# -gt 3 ]]; then
    echo "Usage: $0 <model .keras> [cacophony meta dir] [tier1 meta dir]" >&2
    exit 1
fi
model=$1
cacophony_dir=${2:-/data/audio-data/audio-rec/}
tier1_dir=${3:-/data2/audio-training/tier1}
if [[ ! -f "$model" ]]; then
    echo "No model $model" >&2
    exit 1
fi
CONFIRMED_CACOPHONY=${CONFIRMED_CACOPHONY:-1}
name=$(basename "$model" .keras)
out=cacophony-embeddings/$name
cacophony_probe=$out/probe-cacophony.joblib
tier1_probe=$out/probe-tier1.joblib
combined_probe=$out/probe-combined.joblib
mkdir -p "$out" logs
# exported so the python processes below see them, PCI_BUS_ID so the number
# matches nvidia-smi. Keeps an existing CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
echo "CUDA_VISIBLE_DEVICES $CUDA_VISIBLE_DEVICES, tensorflow sees:"
TF_CPP_MIN_LOG_LEVEL=3 python3 -c '
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
for i, gpu in enumerate(gpus):
    name = tf.config.experimental.get_device_details(gpu).get("device_name", gpu.name)
    print(f"  GPU:{i} {name}")
if not gpus:
    print("  no GPUs, running on the CPU")
'

# the cacophony windows are trained on only inside its confirmed tracks
cacophony_confirmed=()
if [[ "$CONFIRMED_CACOPHONY" == 1 ]]; then
    cacophony_confirmed=("$out/cacophony")
fi

echo "Embedding $cacophony_dir with $name"
python3 cacophonyembed.py "$cacophony_dir" --model "$model" --out "$out/cacophony" \
    2>&1 | tee "logs/embed-$name-cacophony.txt"

echo "Cacophony probe: out of fold on the cacophony data, saving it to $cacophony_probe"
python3 perchembed.py --analyse --out "$out/cacophony" \
    ${cacophony_confirmed[@]:+--confirmed-dirs "${cacophony_confirmed[@]}"} \
    --flags-out "cacophony-flags-$name.csv" --save-probe "$cacophony_probe" \
    2>&1 | tee "logs/analyse-$name.txt"

echo "Embedding $tier1_dir with $name, 3s windows 1s overlap"
python3 cacophonyembed.py "$tier1_dir" --model "$model" --out "$out/tier1" \
    --overlap 1 2>&1 | tee "logs/embed-$name-tier1.txt"

echo "Cacophony probe on the tier1 windows"
# --include-bird keeps windows only tagged bird so every window is scored
python3 perchembed.py --analyse --out "$out/tier1" --load-probe "$cacophony_probe" \
    --include-bird --flags-out "tier1-probe-$name.csv" \
    2>&1 | tee "logs/probe-$name-tier1.txt"

echo "Tier1 probe: confirmed tier1 windows, out of fold by plot, saving it to $tier1_probe"
rm -f "$tier1_probe"
python3 perchembed.py --analyse --out "$out/tier1" --confirmed-dirs "$out/tier1" \
    --include-bird --flags-out "tier1-flags-tier1-probe-$name.csv" \
    --save-probe "$tier1_probe" \
    2>&1 | tee "logs/analyse-$name-tier1-probe.txt"
if [[ -f "$tier1_probe" ]]; then
    echo "Tier1 probe on the cacophony windows"
    python3 perchembed.py --analyse --out "$out/cacophony" --load-probe "$tier1_probe" \
        --flags-out "cacophony-flags-tier1-probe-$name.csv" \
        2>&1 | tee "logs/probe-$name-cacophony-tier1-probe.txt"
else
    echo "No tier1 probe (no confirmed-tracks in $tier1_dir?), not scoring the" \
        "cacophony windows with it"
fi

echo "Combined probe: cacophony and confirmed tier1 windows, both out of fold," \
    "saving it to $combined_probe"
python3 perchembed.py --analyse --out "$out/cacophony" --also "$out/tier1" \
    --confirmed-dirs "$out/tier1" "${cacophony_confirmed[@]}" --include-bird \
    --flags-out "combined-probe-cacophony-$name.csv" \
    --also-flags-out "combined-probe-tier1-$name.csv" --save-probe "$combined_probe" \
    2>&1 | tee "logs/analyse-$name-combined-probe.txt"
