"""Tag the tracks of downloaded xeno-canto recordings from their BirdNET and
cacophony model predictions (added by addtracks.py).

Each folder's name is the label its recordings are for, e.g. xenocanto/yellow2.
A track is tagged with that label when BirdNET or the model finds it:

  BirdNET  a detection on the track >= --birdnet-threshold whose species maps to
           the label (or is the recording's own xeno-canto species, so sheep and
           goat folders work too)
  model    the label's maximum over the track's windows >= its threshold (from
           --thresholds, else --default-threshold), sheep and goat use "animal"

Tracks where neither finds it get no tags, unless --both-tags: then they are
tagged with any other bird BirdNET and the model both find on them. These
are a track's main tags. On a track with main tags any other bird BirdNET finds
is tagged too with "secondary": true, the model alone only adds secondaries
with --model-secondary (it calls overseas birds our labels, e.g. every
yellowhammer track eurbla at ~0.78). Each tag says where it came from, "from":
birdnet, cacophony or both, and "model_has_label" whether the model has the
label so could have found it too (left out if the recording has no model
scores). build.py --tag-from both uses it. Tags this script added before (those with "from")
are replaced, other tags are kept.

A secondary bird is often in only part of a track, so tagging the whole track
labels audio it isn't in. --window-tracks instead puts each secondary BirdNET
finds on a new track of exactly the BirdNET window (3s) it was found in, with
the track's main tags that were found in that window: by BirdNET in it, or by
the model in a window overlapping at least half of it ("generated_by": "xeno_auto_tags", "source_track"
the track it came from, its BirdNET results and its rms data for the window).
The window is the audio BirdNET judged, so a sample of it has the bird.
--shrink-tracks shortens a track with main tags to the windows (BirdNET's or the
model's) its main tags were found in, keeping its times in original_start and
original_end, e.g. a 10-16s track whose bird is only found at 10-13s becomes
10-13s. Its rms data still starts at original_start.

Every run first removes the tracks it made before and gives shrunk tracks their
original times back, so it can be re-run with other settings.

python3 scripts/xeno_auto_tags.py /data/audio-data/xenocanto/* \\
    --thresholds ~/cacophony/classifier-data/audio-training/spect/v14/spectv14Cap5000/confusion-val_loss-thresholds-matches.npz \\
    --both-tags --window-tracks --shrink-tracks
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
# a window track gets a main tag the model found in a window overlapping at
# least this fraction of it, the model's windows don't line up with BirdNET's
MIN_MODEL_OVERLAP = 0.5
# marks the tracks this script makes, so a re-run can remove them
GENERATED_BY = "xeno_auto_tags"
# rms data per frame from the track's rms start (rmsdata.py), sliced for a
# window track, and the settings it was made with, copied
RMS_LISTS = ["upper_rms", "noise_rms", "bird_rms", "track_rms"]
RMS_KEYS = [
    "upper_noise_bin",
    "lower_nose_bin",
    "bird_rms_bin",
    "track_rms_bin",
    "rms_hop_length",
    "rms_sr",
]


def model_scores(track):
    """Each label's maximum over all the track's cacophony model windows"""
    windows = [w for r in track.get("cacophony-model") or [] for w in r["windows"]]
    return max_scores(windows)


def detection_code(d, taxonomy, target_scientific, label):
    """The label a BirdNET detection is, the recording's own species is the
    folder's label, None if it isn't a bird"""
    if d["scientific_name"].lower() == target_scientific:
        return label
    taxon = bc.detection_taxon(d, taxonomy)
    if taxon is None:
        return None
    return bc.training_code(taxon["code"])


def birdnet_windows(track, taxonomy, target_scientific, label, threshold):
    """{(start, end): {label: confidence}} of the track's BirdNET windows, the
    detections >= threshold in each"""
    windows = {}
    for d in track.get("birdnet") or []:
        if d["confidence"] < threshold:
            continue
        code = detection_code(d, taxonomy, target_scientific, label)
        if code is None:
            continue
        found = windows.setdefault((d["start"], d["end"]), {})
        found[code] = max(found.get(code, 0.0), d["confidence"])
    return windows


def birdnet_found(windows, threshold):
    """{label: confidence} over all the windows, detections >= threshold"""
    found = {}
    for window in windows.values():
        for code, conf in window.items():
            if conf >= threshold:
                found[code] = max(found.get(code, 0.0), conf)
    return found


def model_found(scores, thresholds, default):
    return {
        l: v
        for l, v in scores.items()
        if l not in NOT_BIRDS and v >= thresholds.get(l, default)
    }


def model_windows(track, labels, thresholds, default):
    """[(start, end)] of the track's model windows scoring any of labels at or
    over its threshold"""
    return [
        (w["start"], w["end"])
        for r in track.get("cacophony-model") or []
        for w in r["windows"]
        if any(w["scores"].get(l, 0.0) >= thresholds.get(l, default) for l in labels)
    ]


def make_tag(label, birdnet, model, secondary, model_labels):
    source = "both" if birdnet and model else "birdnet" if birdnet else "cacophony"
    tag = {"from": source, "automatic": False, "what": label, "ebird_id": label}
    if model_labels:
        # whether the model could have found it too, build.py --tag-from both
        # keeps BirdNET's tags of labels it couldn't
        tag["model_has_label"] = MODEL_LABEL.get(label, label) in model_labels
    if secondary:
        tag["secondary"] = True
    return tag


def restore(tracks):
    """The tracks without the ones this script made, shrunk ones with their
    original times back"""
    kept = [t for t in tracks if t.get("generated_by") != GENERATED_BY]
    for t in kept:
        if "original_start" in t:
            t["start"] = t.pop("original_start")
            t["end"] = t.pop("original_end")
    return kept


def window_rms(track, start, end):
    """The track's rms data over start - end, empty if it has none"""
    if "upper_rms" not in track:
        return {}
    frame = track.get("rms_hop_length", 281) / track.get("rms_sr", 48000)
    # the rms data starts where the track did when it was made
    rms_start = track.get("rms_start", track.get("original_start", track["start"]))
    first = max(0, int(round((start - rms_start) / frame)))
    last = first + int(round((end - start) / frame)) + 1
    rms = {k: track[k] for k in RMS_KEYS if k in track}
    for k in RMS_LISTS:
        if k in track:
            rms[k] = track[k][first:last]
    return rms


def shrink(track, windows):
    """Shortens the track to span the windows, its times kept in original_start
    and original_end. Never longer than the track was, returns the seconds cut"""
    if not windows:
        return 0
    start = max(track["start"], min(s for s, _ in windows))
    end = min(track["end"], max(e for _, e in windows))
    cut = (start - track["start"]) + (track["end"] - end)
    if end <= start or cut <= 0.01:
        return 0
    track["original_start"] = track["start"]
    track["original_end"] = track["end"]
    track["start"] = round(start, 3)
    track["end"] = round(end, 3)
    return cut


def tag_recording(txt, label, a, thresholds, taxonomy, counts):
    with open(txt) as f:
        meta = json.load(f)
    key = "Tracks" if "Tracks" in meta or "tracks" not in meta else "tracks"
    tracks = restore(meta.get(key) or [])
    if a.restore_only:
        meta[key] = tracks
        if not a.dry_run:
            with open(txt, "w") as f:
                json.dump(meta, f, indent=4)
        return
    target_scientific = meta.get("additionalMetadata", {}).get("scientific", "").lower()
    model_label = MODEL_LABEL.get(label, label)
    # the model's labels, from its scores on any track
    model_labels = {l for t in tracks for l in model_scores(t)}
    ids = [t.get("id") for t in tracks]
    next_id = max(ids) + 1 if ids and all(isinstance(i, int) for i in ids) else None
    window_list = []
    for track in tracks:
        scores = model_scores(track)
        windows = birdnet_windows(
            track,
            taxonomy,
            target_scientific,
            label,
            min(a.birdnet_threshold, a.secondary_threshold),
        )
        bn = birdnet_found(windows, a.birdnet_threshold)
        model = model_found(scores, thresholds, a.default_threshold)
        model_target = scores.get(model_label, 0.0) >= thresholds.get(
            model_label, a.default_threshold
        )

        tags = [t for t in track.get("tags", []) if "from" not in t]
        main_tags = []
        if label in bn or model_target:
            main_tags = [make_tag(label, label in bn, model_target, False, model_labels)]
            counts[(label, main_tags[0]["from"])] += 1
        elif a.both_tags:
            # no target, only birds both BirdNET and the model find
            agreed = sorted((set(bn) & set(model)) - {label, model_label})
            main_tags = [make_tag(l, True, True, False, model_labels) for l in agreed]
            for l in agreed:
                counts[("both-only", l)] += 1
        if not main_tags:
            # tracks without main tags get no tags, not even secondaries
            track["tags"] = tags
            continue
        tags.extend(main_tags)
        main = {t["what"] for t in main_tags} | (
            {model_label} if label in {t["what"] for t in main_tags} else set()
        )

        others = set(bn) | set(model) if a.model_secondary else set(bn)
        if a.window_tracks:
            # BirdNET's secondaries go on window tracks, the model's alone stay
            # here as their windows aren't BirdNET's
            others = set(model) - set(bn) if a.model_secondary else set()
        for other in sorted(others - main):
            tags.append(make_tag(other, other in bn, other in model, True, model_labels))
            counts[("secondary", tags[-1]["from"])] += 1
        track["tags"] = tags

        # shrink first so window tracks only get the main tags where the main
        # bird was found
        if a.shrink_tracks:
            found_in = [
                w
                for w, found in windows.items()
                if any(found.get(l, 0.0) >= a.birdnet_threshold for l in main)
            ]
            found_in += model_windows(track, main, thresholds, a.default_threshold)
            length = track["end"] - track["start"]
            cut = shrink(track, found_in)
            if cut:
                counts[("shrunk", "")] += 1
                counts[("shrunk seconds", "")] += cut
                counts[("shrunk from seconds", "")] += length

        if a.window_tracks:
            # where the model found each main tag
            main_model_windows = {
                t["what"]: model_windows(
                    track,
                    {MODEL_LABEL.get(t["what"], t["what"])},
                    thresholds,
                    a.default_threshold,
                )
                for t in main_tags
            }
            for (start, end), found in sorted(windows.items()):
                birds = sorted(
                    c for c, v in found.items() if v >= a.secondary_threshold and c not in main
                )
                if not birds:
                    continue
                # only the main tags found in this window
                wtags = [
                    dict(t)
                    for t in main_tags
                    if found.get(t["what"], 0.0) >= a.birdnet_threshold
                    or any(
                        min(end, m_end) - max(start, m_start)
                        >= MIN_MODEL_OVERLAP * (end - start)
                        for m_start, m_end in main_model_windows[t["what"]]
                    )
                ]
                for bird in birds:
                    wtags.append(make_tag(bird, True, bird in model, True, model_labels))
                    counts[("window secondary", wtags[-1]["from"])] += 1
                window = {
                    "id": None,
                    "start": start,
                    "end": end,
                    "minFreq": track.get("minFreq"),
                    "maxFreq": track.get("maxFreq"),
                    "automatic": True,
                    "generated_by": GENERATED_BY,
                    # the build samples exactly this window, see audiodataset
                    "window_track": True,
                    "source_track": track.get("id"),
                    "tags": wtags,
                    "birdnet": [
                        d
                        for d in track.get("birdnet") or []
                        if d["start"] == start and d["end"] == end
                    ],
                }
                for k in ("birdnet_model", "birdnet_stride"):
                    if k in track:
                        window[k] = track[k]
                window.update(window_rms(track, start, end))
                window_list.append(window)

    for i, window in enumerate(window_list):
        if next_id is not None:
            window["id"] = next_id + i
        else:
            window["id"] = f"{window['source_track']}_w{i}"
    meta[key] = tracks + window_list
    counts[("tracks", "")] += len(tracks)
    counts[("window tracks", "")] += len(window_list)
    if not a.dry_run:
        with open(txt, "w") as f:
            json.dump(meta, f, indent=4)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "dirs",
        nargs="+",
        help="Label folders, each named by its label, or metadata .txt files of one",
    )
    p.add_argument(
        "--label", help="The label of .txt files given directly, default their folder's name"
    )
    p.add_argument("--thresholds", help="Model metadata.txt or confusion .npz")
    p.add_argument("--default-threshold", type=float, default=0.5)
    p.add_argument("--birdnet-threshold", type=float, default=0.5)
    p.add_argument(
        "--secondary-threshold",
        type=float,
        help="BirdNET confidence for a secondary, default --birdnet-threshold",
    )
    p.add_argument(
        "--taxonomy",
        default=str(Path(__file__).parent.parent / "eBird_taxonomy_v2024.csv"),
    )
    p.add_argument(
        "--model-secondary",
        action="store_true",
        help="Also tag other birds only the model finds as secondary",
    )
    p.add_argument(
        "--both-tags",
        action="store_true",
        help="Tag tracks without the folder's bird with the birds BirdNET and "
        "the model both find on them",
    )
    p.add_argument(
        "--window-tracks",
        action="store_true",
        help="Put BirdNET's secondaries on new tracks of the window they were "
        "found in, with the track's main tags, rather than on the whole track",
    )
    p.add_argument(
        "--shrink-tracks",
        action="store_true",
        help="Shorten tracks to the windows their main tags were found in",
    )
    p.add_argument(
        "--restore-only",
        action="store_true",
        help="Only undo an earlier run: remove its window tracks and give shrunk "
        "tracks their original times back, e.g. before addtracks.py redoes "
        "BirdNET on the tracks",
    )
    p.add_argument("--dry-run", action="store_true", help="Count, don't write")
    a = p.parse_args()
    if a.secondary_threshold is None:
        a.secondary_threshold = a.birdnet_threshold

    thresholds = load_thresholds(a.thresholds, a.default_threshold) if a.thresholds else {}
    taxonomy = bc.load_taxonomy(a.taxonomy)
    groups = {}
    for d in map(Path, a.dirs):
        if d.is_dir():
            groups.setdefault(d.name, []).extend(sorted(d.glob("*.txt")))
        elif d.suffix == ".txt":
            groups.setdefault(a.label or d.resolve().parent.name, []).append(d)
    for label, files in groups.items():
        counts = Counter()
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
        both = {k[1]: v for k, v in counts.items() if k[0] == "both-only"}
        if a.both_tags:
            print(f"  tagged only by both models agreeing: {both}", flush=True)
        if a.window_tracks:
            window_secondary = {
                k[1]: v for k, v in counts.items() if k[0] == "window secondary"
            }
            print(
                f"  {counts[('window tracks', '')]} window tracks, secondaries"
                f" {window_secondary}",
                flush=True,
            )
        if a.shrink_tracks:
            n = counts[("shrunk", "")]
            print(
                f"  {n} tracks shrunk, {counts[('shrunk seconds', '')]:.0f}s of"
                f" {counts[('shrunk from seconds', '')]:.0f}s cut",
                flush=True,
            )


if __name__ == "__main__":
    main()
