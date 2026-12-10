"""Tag the tracks of downloaded xeno-canto recordings from their BirdNET and
cacophony model predictions (added by addtracks.py).

Each folder's name is the label its recordings are for, e.g. xenocanto/yellow2.
A track is tagged with that label when BirdNET or the model finds it:

  BirdNET  a detection on the track >= --birdnet-threshold whose species maps to
           the label (or is the recording's own xeno-canto species, so sheep and
           goat folders work too)
  model    the label's maximum over the track's windows >= its threshold (from
           --thresholds, else --default-threshold), sheep and goat use "animal"

Tracks where neither finds it get no tags. On a tagged track any other bird
BirdNET finds is tagged too with "secondary": true, the model
alone only adds secondaries with --model-secondary (it calls overseas birds our
labels, e.g. every yellowhammer track eurbla at ~0.78). Each tag says
where it came from, "from": birdnet, cacophony or both. Tags this script added
before (those with "from") are replaced, other tags are kept.

python3 scripts/xeno_auto_tags.py /data/audio-data/xenocanto/* \\
    --thresholds ~/cacophony/classifier-data/audio-training/spect/v14/spectv14Cap5000/confusion-val_loss-thresholds-matches.npz
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from summit_night_calls import NOT_BIRDS  # noqa: E402
from cap_birdnet_csv import load_thresholds, max_scores  # noqa: E402
import birdnetcompare as bc  # noqa: E402

# folders whose label the model only has as a group
MODEL_LABEL = {"sheep": "animal", "goat": "animal"}


def model_scores(track):
    """Each label's maximum over all the track's cacophony model windows"""
    windows = [w for r in track.get("cacophony-model") or [] for w in r["windows"]]
    return max_scores(windows)


def birdnet_found(track, taxonomy, target_scientific, label, threshold):
    """{label: confidence} of BirdNET's detections >= threshold, detections of
    the recording's own species count as the folder's label"""
    found = {}
    for d in track.get("birdnet") or []:
        if d["confidence"] < threshold:
            continue
        if d["scientific_name"].lower() == target_scientific:
            code = label
        else:
            taxon = bc.detection_taxon(d, taxonomy)
            if taxon is None:
                continue
            code = bc.training_code(taxon["code"])
        found[code] = max(found.get(code, 0.0), d["confidence"])
    return found


def model_found(scores, thresholds, default):
    return {
        l: v
        for l, v in scores.items()
        if l not in NOT_BIRDS and v >= thresholds.get(l, default)
    }


def make_tag(label, birdnet, model, secondary):
    source = "both" if birdnet and model else "birdnet" if birdnet else "cacophony"
    tag = {"from": source, "automatic": False, "what": label, "ebird_id": label}
    if secondary:
        tag["secondary"] = True
    return tag


def tag_recording(txt, label, a, thresholds, taxonomy, counts):
    with open(txt) as f:
        meta = json.load(f)
    tracks = meta.get("Tracks") or meta.get("tracks") or []
    target_scientific = meta.get("additionalMetadata", {}).get("scientific", "").lower()
    model_label = MODEL_LABEL.get(label, label)
    for track in tracks:
        scores = model_scores(track)
        bn = birdnet_found(track, taxonomy, target_scientific, label, a.birdnet_threshold)
        model = model_found(scores, thresholds, a.default_threshold)
        model_target = scores.get(model_label, 0.0) >= thresholds.get(
            model_label, a.default_threshold
        )

        tags = [t for t in track.get("tags", []) if "from" not in t]
        # tracks without the target bird get no tags, not even secondaries
        if label in bn or model_target:
            tags.append(make_tag(label, label in bn, model_target, False))
            counts[(label, tags[-1]["from"])] += 1
            others = set(bn) | set(model) if a.model_secondary else set(bn)
            for other in sorted(others - {label, model_label}):
                tags.append(make_tag(other, other in bn, other in model, True))
                counts[("secondary", tags[-1]["from"])] += 1
        track["tags"] = tags
    counts[("tracks", "")] += len(tracks)
    if not a.dry_run:
        with open(txt, "w") as f:
            json.dump(meta, f, indent=4)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("dirs", nargs="+", help="Label folders, each named by its label")
    p.add_argument("--thresholds", help="Model metadata.txt or confusion .npz")
    p.add_argument("--default-threshold", type=float, default=0.5)
    p.add_argument("--birdnet-threshold", type=float, default=0.5)
    p.add_argument(
        "--taxonomy",
        default=str(Path(__file__).parent.parent / "eBird_taxonomy_v2024.csv"),
    )
    p.add_argument(
        "--model-secondary",
        action="store_true",
        help="Also tag other birds only the model finds as secondary",
    )
    p.add_argument("--dry-run", action="store_true", help="Count, don't write")
    a = p.parse_args()

    thresholds = load_thresholds(a.thresholds, a.default_threshold) if a.thresholds else {}
    taxonomy = bc.load_taxonomy(a.taxonomy)
    for d in map(Path, a.dirs):
        if not d.is_dir():
            continue
        label = d.name
        counts = Counter()
        files = sorted(d.glob("*.txt"))
        print(f"{label}: {len(files)} files", flush=True)
        for i, txt in enumerate(files, 1):
            if i % 50 == 0:
                print(f"  {label} {i}/{len(files)}", flush=True)
            try:
                tag_recording(txt, label, a, thresholds, taxonomy, counts)
            except (json.JSONDecodeError, UnicodeDecodeError, KeyError) as e:
                print(f"{txt} skipped: {e!r}", flush=True)
        tagged = {k[1]: v for k, v in counts.items() if k[0] == label}
        secondary = {k[1]: v for k, v in counts.items() if k[0] == "secondary"}
        print(
            f"{label}: {counts[('tracks', '')]} tracks, {sum(tagged.values())} tagged"
            f" {tagged}, {sum(secondary.values())} secondary tags {secondary}",
            flush=True,
        )


if __name__ == "__main__":
    main()
