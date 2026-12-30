import argparse
from pathlib import Path
import tensorflow as tf
import shutil
import csv
import json
from utils import get_ebird_ids_to_labels
from birdsconfig import RELABEL_MAP
from badwinner2 import MagTransform
# registers MelSpectrogram, models with mel_in_model don't load without it
import mellayer  # noqa: F401

# Script used to prepare model for deployment

TAXONOMY_FILE = Path("eBird_taxonomy_v2024.csv")
# RELABEL_MAP keys that are eBird codes of a different bird to the label they
# map to, old tags used them by mistake. brncre is the North American Brown
# Creeper, not the NZ one (pipipi1), it would let pipipi through there
NOT_LABEL_EBIRD_IDS = {"brncre"}


def taxonomy_codes():
    with TAXONOMY_FILE.open(encoding="utf-8-sig") as f:
        return {row["SPECIES_CODE"] for row in csv.DictReader(f)}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-w", "--weights", help="Weights to freeze in model")
    parser.add_argument(
        "--threshold-floor",
        type=float,
        default=0.25,
        help="Lowest per label threshold, the validation thresholds "
        "(original_thresholds) below this are raised to it in thresholds",
    )
    parser.add_argument(
        "--bird-min-labels",
        type=int,
        default=2,
        help="audio-analysis tags a track bird when no bird label passes its "
        "threshold but at least this many bird labels score --bird-min-score, "
        "0 for no bird rule",
    )
    parser.add_argument(
        "--bird-min-score",
        type=float,
        default=0.2,
        help="Score a bird label needs to count towards --bird-min-labels",
    )
    parser.add_argument(
        "--name",
        help="Model name for the metadata's name, audio-analysis reports "
        "predictions under it, default keeps the training name",
    )
    parser.add_argument("model", help="Model keras file")
    parser.add_argument("out_dir", help="Path to save to")

    args = parser.parse_args()
    args.model = Path(args.model)
    args.out_dir = Path(args.out_dir)
    return args


# convert model labels to the exact text used on the api server
# and add ebird id list
def format_metadata(metadata):
    lbl_paths = Path("label_paths.json")
    with lbl_paths.open("r") as f:
        lbl_metadata = json.load(f)

    hyphenated_lbls = {}
    for lbl in lbl_metadata.keys():
        hyphenated_lbls[lbl.replace(" ", "-")] = lbl
    # metadata["ebird_labels"] = metadata["labels"].copy()
    ebird_labels = metadata["ebird_labels"]
    ebird_map = get_ebird_ids_to_labels()
    # this shouldn't be in there as isn't a proper id, comes from `classes.csv` helper file from Doc
    del ebird_map["weta"]

    text_labels = []
    for ebird_id in ebird_labels:
        e_text_labels = ebird_map.get(ebird_id, [ebird_id])
        match = None
        for text_label in e_text_labels:
            if text_label in hyphenated_lbls:
                match = hyphenated_lbls[text_label]
                # print(f"Found match ebird {ebird_id} textual: {text_label}  {match}")
                break
        if match is None:
            print("Could not find api name for ", ebird_id, e_text_labels)
            match = ebird_id
            # raise Exception(f"Could not find api name for {ebird_id}  {text_labels}")
        text_labels.append(match)
    print(f"Converted ebird labels {ebird_labels} to api text labels is {text_labels}")
    metadata["labels"] = text_labels

    print("Findig all ebird ids under lbls")
    remapped_lbls = metadata["remapped_labels"]
    lbl_to_ebirds = {}
    for k, v in remapped_lbls.items():
        if v == -1:
            continue

        if k not in ebird_map:
            continue
        ebird_id = ebird_labels[v]
        if k not in ebird_map:
            continue
        if ebird_id not in lbl_to_ebirds:
            lbl_to_ebirds[ebird_id] = []
        lbl_to_ebirds[ebird_id].append(k)

    # remapped_labels only has the tags the dataset had, add every ebird id
    # RELABEL_MAP merges into a label (all the kiwi species into kiwi,
    # subspecies into their species), the location filter matches on these
    # ebird_map only has codes some name still maps to, utils maps "redpoll"
    # to comred so redpol1 (the 2024 taxonomy's redpoll species) isn't in it,
    # check codes against the taxonomy too
    codes = taxonomy_codes()
    for k, v in RELABEL_MAP.items():
        if k in NOT_LABEL_EBIRD_IDS:
            continue
        if v in ebird_labels and (k in ebird_map or k in codes):
            lbl_to_ebirds.setdefault(v, []).append(k)

    ebird_ids = []
    for lbl in ebird_labels:
        lbl_ebird_ids = set()
        if lbl in ebird_map:
            lbl_ebird_ids.add(lbl)
        if lbl in lbl_to_ebirds:
            lbl_ebird_ids.update(lbl_to_ebirds[lbl])
        lbl_ebird_ids = list(lbl_ebird_ids)
        lbl_ebird_ids.sort()
        ebird_ids.append(lbl_ebird_ids)
    metadata["ebird_ids"] = ebird_ids
    return metadata


def main():
    args = parse_args()
    print(f"Loading {args.model}")
    model = tf.keras.models.load_model(
        str(args.model),
        compile=False,
    )
    model.trainable = False
    if args.weights is not None:
        print(f"With weights {args.weights}")
        model.load_weights(str(args.weights))
    model.summary()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_model = args.out_dir / "audioModel.keras"
    print("Saving to ", out_model)
    model.save(out_model)
    shutil.copyfile(args.model.parent / "metadata.txt", args.out_dir / "metadata.txt")

    # save ebird ids
    metadata_file = args.out_dir / "metadata.txt"
    print("Fomatting ", metadata_file)

    with metadata_file.open("r") as f:
        meta = json.load(f)
    meta = format_metadata(meta)
    # the per label thresholds audio-analysis uses, original_thresholds (the
    # F1 best on the validation set) is left as training wrote it
    original = meta.get("original_thresholds")
    if original:
        meta["threshold_floor"] = args.threshold_floor
        meta["thresholds"] = {
            label: max(t, args.threshold_floor) for label, t in original.items()
        }
        raised = {l: round(t, 2) for l, t in original.items() if t < args.threshold_floor}
        print(f"Thresholds raised to {args.threshold_floor}: {raised}")
    if args.name:
        meta["name"] = args.name
    meta["bird_min_labels"] = args.bird_min_labels
    meta["bird_min_score"] = args.bird_min_score

    with open(args.out_dir / "metadata.txt", "w") as f:
        json.dump(meta, f, indent=4)


if __name__ == "__main__":
    main()
