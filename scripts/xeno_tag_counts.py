"""Tally the tags xeno_auto_tags.py put on the tracks of xeno-canto metadata.

Counts tracks per label by where the tag came from ("from": cacophony,
birdnet or both, "other" for tags without "from" e.g. human ones), split into
primary tags (the folder's own label) and secondary ones (other birds BirdNET
found on the track). Also tallies the label combinations on each track, e.g.
eurbla+sonthr1, and how many recordings and tracks have no tags.

python3 scripts/xeno_tag_counts.py /data/audio-data/xenocanto
python3 scripts/xeno_tag_counts.py /data/audio-data/xenocanto/yellow2 --combo-sources
python3 scripts/xeno_tag_counts.py /data/audio-data/xenocanto --csv xeno-tags.csv
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

SOURCES = ["cacophony", "birdnet", "both", "other"]


def metadata_files(paths):
    """Every .txt under the paths (files or dirs, searched recursively)"""
    for p in paths:
        p = Path(p).expanduser()
        if p.is_dir():
            yield from sorted(p.rglob("*.txt"))
        elif p.suffix == ".txt":
            yield p


def load(path):
    try:
        with open(path) as f:
            rec = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return None
    return rec if isinstance(rec, dict) and "id" in rec else None


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("paths", nargs="+", help="xeno-canto dirs or metadata .txt files")
    p.add_argument(
        "--combo-sources",
        action="store_true",
        help="Also tally combinations with each tag's source, e.g. yellow2(both)+eurbla(birdnet)",
    )
    p.add_argument("--top", type=int, default=40, help="Combinations to print")
    p.add_argument("--csv", help="Also write the per label counts to this csv")
    a = p.parse_args()

    # label -> kind (primary/secondary) -> source -> tracks
    counts = defaultdict(lambda: defaultdict(Counter))
    combos = Counter()
    combo_sources = Counter()
    recs = recs_untagged = tracks = tracks_untagged = 0
    folder_recs = Counter()

    for txt in metadata_files(a.paths):
        rec = load(txt)
        if rec is None:
            continue
        recs += 1
        folder_recs[txt.parent.resolve().name] += 1
        rec_tagged = False
        for t in rec.get("Tracks") or rec.get("tracks") or []:
            tracks += 1
            tags = [g for g in t.get("tags") or [] if g.get("what")]
            if not tags:
                tracks_untagged += 1
                continue
            rec_tagged = True
            labels = {}
            for g in tags:
                source = g.get("from", "other")
                kind = "secondary" if g.get("secondary") else "primary"
                counts[g["what"]][kind][source] += 1
                # a label tagged twice on a track keeps its first source
                labels.setdefault(g["what"], source)
            combos["+".join(sorted(labels))] += 1
            if a.combo_sources:
                combo_sources[
                    "+".join(f"{l}({s})" for l, s in sorted(labels.items()))
                ] += 1
        if not rec_tagged:
            recs_untagged += 1

    print(
        f"{recs} recordings ({recs_untagged} with no tags), {tracks} tracks"
        f" ({tracks_untagged} with no tags)\n"
    )
    print("Recordings per folder:", dict(folder_recs.most_common()), "\n")

    header = f"{'label':12}{'kind':10}" + "".join(f"{s:>10}" for s in SOURCES) + f"{'total':>9}"
    print(header)
    rows = []
    order = sorted(counts, key=lambda l: -sum(sum(c.values()) for c in counts[l].values()))
    for label in order:
        for kind in ("primary", "secondary"):
            c = counts[label][kind]
            if not c:
                continue
            total = sum(c.values())
            print(f"{label:12}{kind:10}" + "".join(f"{c[s]:10}" for s in SOURCES) + f"{total:9}")
            rows.append({"label": label, "kind": kind, **{s: c[s] for s in SOURCES}, "total": total})

    multi = sum(n for k, n in combos.items() if "+" in k)
    print(f"\nTrack label combinations ({multi} of {sum(combos.values())} tagged tracks have 2+ labels)")
    for combo, n in combos.most_common(a.top):
        print(f"  {n:7}  {combo}")
    if a.combo_sources:
        print("\nCombinations with sources")
        for combo, n in combo_sources.most_common(a.top):
            print(f"  {n:7}  {combo}")

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["label", "kind", *SOURCES, "total"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {a.csv}")


if __name__ == "__main__":
    main()
