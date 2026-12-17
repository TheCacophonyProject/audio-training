"""One off: find recordings whose metadata location is wrong, lat == lng (e.g.
lat -43.6 lng -43.6, in the South Atlantic) or 0, 0, which made addtracks' geo
model expect almost none of our birds there. Read only.

    python3 scripts/check_locations.py /data/audio-data/audio-rec

For each group / device / station with bad locations: how many, their date
range, an example recording id and location, and the location of one of its
recordings that looks right, if it has any.
"""

import argparse
import collections
import json
from pathlib import Path


def location(meta):
    loc = meta.get("location")
    if isinstance(loc, list):
        loc = loc[0] if loc else None
    if not isinstance(loc, dict):
        return None
    if loc.get("lat") is None or loc.get("lng") is None:
        return None
    return loc["lat"], loc["lng"]


def problem(lat, lng):
    if lat == 0 and lng == 0:
        return "0, 0"
    if lat == lng:
        return "lat == lng"
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("dir", help="Metadata .txt files, searched recursively")
    a = p.parse_args()

    counts = collections.Counter()
    bad = collections.defaultdict(list)
    good = {}
    unreadable = 0
    for f in sorted(Path(a.dir).rglob("*.txt")):
        try:
            meta = json.loads(f.read_text())
        except (ValueError, OSError):
            unreadable += 1
            continue
        if not isinstance(meta, dict) or "recordingDateTime" not in meta:
            continue
        counts["recordings"] += 1
        loc = location(meta)
        if loc is None:
            counts["no location"] += 1
            continue
        key = (meta.get("groupName"), meta.get("deviceName"), meta.get("stationName"))
        kind = problem(*loc)
        if kind is None:
            counts["location looks right"] += 1
            good.setdefault(key, loc)
            continue
        counts[kind] += 1
        bad[key].append((meta.get("recordingDateTime") or "", meta.get("id"), kind, loc))

    print(f"{dict(counts)}, {unreadable} unreadable files")
    print(f"\n{len(bad)} group / device / station with bad locations, most first:")
    for key, recs in sorted(bad.items(), key=lambda kv: -len(kv[1])):
        recs.sort()
        kinds = dict(collections.Counter(r[2] for r in recs))
        first, last = recs[0], recs[-1]
        print(
            f"{len(recs):6d} {key} {kinds} {first[0][:10]} to {last[0][:10]}, "
            f"e.g. rec {first[1]} {first[3]}, a right one: {good.get(key)}"
        )


if __name__ == "__main__":
    main()
