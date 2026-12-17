"""How often BirdNET agrees with human tags of a label, and how long the tagged
tracks are, per dataset, e.g. to see whether tier1's song thrush tags are as
good as the cacophony ones. Reads BirdNET's results addtracks saved, writes
nothing but --out.

    python3 scripts/label_birdnet_check.py \\
        /data2/audio-training/tier1 /data/audio-data/audio-rec \\
        --label sonthr1 --out sonthr1-disagree.csv

Checks the tracks build trains on: a recording's "confirmed-tracks" where it
has them (tier1, build.py --confirmed-tracks), its Tracks otherwise (--tracks
for Tracks always). BirdNET's results are the track's own, its source track's
or the recording's (tier1 has them on the recording).

For each folder: how many tracks have the label, how many have BirdNET
results, how often BirdNET finds the label (>= --threshold) in a window
overlapping the track. When it doesn't: whether the birds it finds instead are
all ones people tagged there too (secondaries, tier1's other_tags, overlapping
human tracks) or not, or it finds no bird, and how often it hears the label
under --threshold (>= --weak). Track lengths. How many recordings people tagged with the label have no confirmed
track of it. The same per source (cacophony group / tier1 site). --out lists
the tracks BirdNET doesn't agree on, to listen to.
"""

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from summit_night_calls import NOT_BIRDS  # noqa: E402
import birdnetcompare as bc  # noqa: E402
from auto_tagger import birdnet_windows  # noqa: E402

TAXONOMY = Path(__file__).resolve().parent.parent / "eBird_taxonomy_v2024.csv"
CONFIRMED_KEY = "confirmed-tracks"


def tag_label(t, cache):
    if t.get("ebird_id"):
        return bc.training_code(t["ebird_id"])
    what = t.get("what")
    if not what:
        return None
    if what not in cache:
        try:
            cache[what] = bc.training_ebird_ids(what)[0]
        except Exception:
            cache[what] = what
    return cache[what]


def human_labels(tags, cache, secondary=False):
    """Our labels of human tags, the main ones or with secondary=True all"""
    labels = set()
    for t in tags or []:
        if t.get("automatic") or (t.get("secondary") and not secondary):
            continue
        if "from" in t or t.get("source") == "auto_tagger":
            continue
        label = tag_label(t, cache)
        if label:
            labels.add(label)
    return labels


def other_birds(meta, track, parent, originals, cache, label):
    """The other labels people tagged where the track is: its own and its
    source track's tags (secondaries too), the recording's other_tags
    (tier1) and other human tracks overlapping it"""
    labels = human_labels(track.get("tags"), cache, True)
    labels |= human_labels(parent.get("tags"), cache, True)
    labels |= human_labels(meta.get("other_tags"), cache, True)
    start, end = track["start"], track["end"]
    for t in originals:
        if t is parent or t.get("window_track") or t.get("start") is None:
            continue
        if min(end, t["end"]) - max(start, t["start"]) > 0:
            labels |= human_labels(t.get("tags"), cache, True)
    labels.discard(label)
    return labels


def source(meta, f):
    return (
        meta.get("groupName")
        or meta.get("site")
        or f.name.split("_")[0].split("-")[0]
    )


def check(folder, a, taxonomy, rows):
    stats = defaultdict(Counter)
    lengths = defaultdict(list)
    instead = Counter()
    cache = {}
    files = sorted(Path(folder).rglob("*.txt"))
    print(f"Reading {len(files)} metadata files in {folder}", file=sys.stderr, flush=True)
    for i, f in enumerate(files):
        if i and i % 2000 == 0:
            print(f"  {i} / {len(files)}", file=sys.stderr, flush=True)
        try:
            meta = json.loads(f.read_text())
        except (ValueError, OSError):
            continue
        if not isinstance(meta, dict):
            continue
        originals = meta.get("Tracks") or meta.get("tracks") or []
        by_id = {str(t.get("id")): t for t in originals}
        confirmed = not a.tracks and meta.get(CONFIRMED_KEY) is not None
        tracks = meta[CONFIRMED_KEY] if confirmed else originals
        src = source(meta, f)

        tagged = any(
            a.label in human_labels(t.get("tags"), cache)
            for t in originals
            if not t.get("window_track")
        )
        has_label = False
        for track in tracks:
            if track.get("window_track") or a.label not in human_labels(
                track.get("tags"), cache
            ):
                continue
            start, end = track.get("start"), track.get("end")
            if start is None or end is None:
                continue
            has_label = True
            for key in ("all", src):
                stats[key]["tracks"] += 1
                lengths[key].append(end - start)
            parent = by_id.get(str(track.get("source_track"))) or {}
            detections = track.get("birdnet") or parent.get("birdnet") or meta.get("birdnet")
            if not detections:
                for key in ("all", src):
                    stats[key]["no BirdNET results"] += 1
                continue
            windows = birdnet_windows(
                {"birdnet": detections}, taxonomy, "", None, min(a.weak, a.threshold)
            )
            heard = Counter()
            for (w_start, w_end), codes in windows.items():
                if min(end, w_end) - max(start, w_start) <= 0:
                    continue
                for code, conf in codes.items():
                    if code not in NOT_BIRDS:
                        heard[code] = max(heard[code], conf)
            found = Counter({c: v for c, v in heard.items() if v >= a.threshold})
            others = other_birds(meta, track, parent, originals, cache, a.label)
            agrees = a.label in found
            if agrees:
                kind = "agrees"
            elif found and set(found) <= others:
                kind = "tagged other bird"
            elif found:
                kind = "untagged bird"
            else:
                kind = "nothing"
            for key in ("all", src):
                stats[key][kind] += 1
                if not agrees and a.label in heard:
                    stats[key]["weakly"] += 1
            if not agrees:
                top = found.most_common(1)
                instead[top[0][0] if top else "nothing"] += 1
                rows.append(
                    {
                        "folder": folder,
                        "source": src,
                        "file": str(f),
                        "track_id": track.get("id"),
                        "confirmed": confirmed,
                        "kind": kind,
                        f"{a.label}_conf": round(heard.get(a.label, 0.0), 2),
                        "tagged_others": " ".join(sorted(others)),
                        "start": round(start, 2),
                        "end": round(end, 2),
                        "length": round(end - start, 2),
                        "birdnet_instead": "; ".join(
                            f"{c} {v:.2f}" for c, v in found.most_common(3)
                        ),
                    }
                )
        if tagged:
            for key in ("all", src):
                stats[key]["tagged recordings"] += 1
                if confirmed and not has_label:
                    stats[key]["tagged, no confirmed track"] += 1
    return stats, lengths, instead


def summary(name, s, lens):
    with_bn = s["tracks"] - s["no BirdNET results"]
    pct = lambda k: f"{s[k] / with_bn:.0%}" if with_bn else "-"  # noqa: E731
    lens = sorted(lens)
    length = ""
    if lens:
        length = (
            f" length median {statistics.median(lens):.1f}s,"
            f" 75% {lens[int(len(lens) * 0.75)]:.1f}s,"
            f" over 10s {sum(x > 10 for x in lens) / len(lens):.0%};"
        )
    return (
        f"{name:30} {s['tracks']:6} tracks, {s['no BirdNET results']:5} without BirdNET,"
        f" agrees {pct('agrees'):>4}, tagged other bird {pct('tagged other bird'):>4},"
        f" untagged bird {pct('untagged bird'):>4}, nothing {pct('nothing'):>4},"
        f" heard weakly {pct('weakly'):>4};{length}"
        f" {s['tagged recordings']} tagged recordings,"
        f" {s['tagged, no confirmed track']} with no confirmed track of it"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("dirs", nargs="+", help="Metadata folders, searched recursively")
    p.add_argument("--label", default="sonthr1", help="Our label, default %(default)s")
    p.add_argument(
        "--threshold", type=float, default=0.5, help="BirdNET confidence, default %(default)s"
    )
    p.add_argument(
        "--weak",
        type=float,
        default=0.1,
        help="Where BirdNET doesn't agree, count the label heard at this or "
        "more as 'heard weakly', default %(default)s",
    )
    p.add_argument(
        "--tracks",
        action="store_true",
        help="Check Tracks even where a recording has confirmed-tracks",
    )
    p.add_argument("--sources", type=int, default=15, help="Sources listed per folder")
    p.add_argument("--out", help="CSV of the tracks BirdNET doesn't agree on")
    a = p.parse_args()

    taxonomy = bc.load_taxonomy(TAXONOMY)
    rows = []
    for folder in a.dirs:
        stats, lengths, instead = check(folder, a, taxonomy, rows)
        print(f"\n== {folder}, {a.label} human tags, BirdNET >= {a.threshold}")
        print(summary("all", stats["all"], lengths["all"]))
        print(f"   where it doesn't agree, BirdNET's top bird: {instead.most_common(10)}")
        sources = sorted(
            (k for k in stats if k != "all"), key=lambda k: -stats[k]["tracks"]
        )
        for k in sources[: a.sources]:
            print(summary(f"  {k}", stats[k], lengths[k]))
    if a.out and rows:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n{len(rows)} tracks BirdNET doesn't agree on in {a.out}")


if __name__ == "__main__":
    main()
