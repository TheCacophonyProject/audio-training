"""Make the metadata .txt of tier1 clips from each folder's csv and the clips'
file names, replacing otherdata.py --tier1 --tracks.

    python3 scripts/tier1meta.py /data2/audio-training/tier1 [--dry-run]

<dir>/<Train_00N> has one csv (filename, primary label, secondary labels, start,
end, with an id first in some) and its clips in train_audio.

A clip without metadata gets:
  - one track over the whole clip, tagged with the csv's bird, and its other
    birds as "secondary" tags. The other birds are in other_tags too
  - signals and loudness, as addtracks.py makes them
Metadata without a tag from a person, e.g. addtracks.py run on a clip before
this, is made again, losing its predictions. Labelled metadata keeps its tracks
and tags.

Every clip whose name can be read then gets what the name says:
Train_001, e.g. AE142_BIRX_120321_102857_016.flac (DOC Tier 1 plot, recorder,
date, start time, clip number):
    id: "AE142_BIRX_120321_102857", site: "AE142", device: "BIRX",
    rec_datetime: "2012-03-21T10:28:57", track id: 16
Train_002, e.g. 00024E7C-..._27.flac (recording UUID, clip start second):
    id: "00024E7C-...", track id: 27
so build.py keeps clips of a site and recorder, or a recording, in one set. The
track also gets the csv's start and end, seconds into the original recording, as
offset_start and offset_end. The first id (the csv's) is kept as backup_id.

Safe to run again, only files that change are written. Run addtracks.py after it
for the predictions, e.g. tier1_hinted_train.sh --add-predictions.
"""

import argparse
import ast
import csv
import functools
import json
import logging
import multiprocessing
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from addtracks import (  # noqa: E402
    add_rms,
    add_signals_and_tracks,
    load_recording,
    write_meta,
)

# some plots have the recorder letter (AR126X) or BIR (L169BIR) appended, the
# site is the leading letters and number
PLOT_RE = re.compile(
    r"^([A-Z]+\d+)[A-Z]*_(BIR[A-Z])_(\d{6}|\d{8})_(\d{6})_(\d+)\.flac$"
)
UUID_RE = re.compile(
    r"^([0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12})_(\d+)\.flac$"
)
LATEST_YEAR = 2025


def load_names():
    """{eBird code: name used as a tag's what, e.g. new-zealand-bellbird}"""
    names = {}
    # the taxonomy's name is used for a code in both
    for file, code, name in (
        ("classes.csv", 2, 1),
        ("eBird_taxonomy_v2024.csv", 2, 4),
    ):
        with open(REPO / file, newline="", encoding="utf-8-sig") as f:
            rows = csv.reader(f)
            next(rows)
            for row in rows:
                label = row[name].lower()
                names[row[code]] = (
                    "kiwi" if "kiwi" in label else label.replace(" ", "-")
                )
    return names


def parse_datetime(date, time):
    # YYYYMMDD or YYMMDD, a few (e.g. CV52_BIRP_311015) are DDMMYY, which can
    # parse as a YYMMDD date in the future
    formats = ["%Y%m%d"] if len(date) == 8 else ["%y%m%d", "%d%m%y"]
    for f in formats:
        try:
            dt = datetime.strptime(date + time, f + "%H%M%S")
        except ValueError:
            continue
        if dt.year <= LATEST_YEAR:
            return dt
    return None


def name_fields(name):
    """(recording fields, track id) from a clip's file name, or None"""
    m = PLOT_RE.match(name)
    if m:
        site, recorder, date, time, clip = m.groups()
        dt = parse_datetime(date, time)
        if dt is None:
            return None
        # BIRA..BIRX repeat at every plot, a recorder is site + device
        return {
            # the original recording, the clip name without the clip number
            "id": name.rsplit("_", 1)[0],
            "site": site,
            "device": recorder,
            "rec_datetime": dt.isoformat(),
        }, int(clip)
    m = UUID_RE.match(name)
    if m:
        return {"id": m.group(1)}, int(m.group(2))
    return None


def read_rows(folder):
    """The clips of a folder's csv, None if it doesn't have one csv"""
    csvs = list(folder.glob("*.csv"))
    if len(csvs) != 1:
        logging.error("%s: expected one csv, found %s", folder, len(csvs))
        return None
    rows = []
    with open(csvs[0], newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for i, row in enumerate(reader, start=1):
            if not row:
                continue
            filename, primary, secondary, start, end = row[-5:]
            rows.append(
                {
                    "id": row[0] if len(row) == 6 else f"{folder}-{i}",
                    "audio": folder / "train_audio" / filename,
                    "primary": primary,
                    "secondary": ast.literal_eval(secondary) if secondary else [],
                    "start": float(start),
                    "end": float(end),
                }
            )
    return rows


def is_labelled(meta):
    """Has a whole track with a tag from a person"""
    return any(
        "end" in track and any(not t.get("automatic") for t in track.get("tags") or [])
        for track in meta.get("Tracks") or meta.get("tracks") or []
    )


def make_meta(row, names):
    def tag(code):
        return {"automatic": False, "what": names[code], "ebird_id": code}

    # the same bird can be listed twice, or as the clip's main bird
    others = [
        c for c in dict.fromkeys(row["secondary"]) if c in names and c != row["primary"]
    ]
    y, sr = load_recording(row["audio"])
    duration = len(y) / sr
    meta = {
        "file": str(row["audio"]),
        "id": row["id"],
        "tag": tag(row["primary"]),
        "state": "complete",
        "duration": round(duration, 3),
        "Tracks": [
            {
                "id": f"{row['id']}_1",
                "start": 0,
                "end": duration,
                "tags": [tag(row["primary"])]
                + [{**tag(c), "secondary": True} for c in others],
            }
        ],
        "other_tags": [tag(c) for c in others],
    }
    # a person's track is never changed, this only adds the signals
    add_signals_and_tracks(meta, y, sr, duration)
    add_rms(meta, y, sr)
    return meta


def add_name_fields(meta, row, fields, track_id):
    tracks = meta.get("Tracks") or meta.get("tracks") or []
    # more than one once auto_tagger.py --hinted has added its windows, the
    # clip's own track has its id by then
    if len(tracks) == 1:
        tracks[0]["id"] = track_id
        tracks[0]["offset_start"] = row["start"]
        tracks[0]["offset_end"] = row["end"]
    # the csv's id, kept once so running again doesn't replace it
    meta.setdefault("backup_id", meta.get("id"))
    meta.update(fields)


def process(row, names, dry_run):
    """Makes or updates one clip's metadata, returns what was done"""
    audio = row["audio"]
    txt = audio.with_suffix(".txt")
    done = []
    try:
        if not audio.exists():
            return ["in the csv but no audio"]
        meta = json.loads(txt.read_text()) if txt.exists() else None
        before = json.dumps(meta)
        if meta is None or not is_labelled(meta):
            if row["primary"] not in names:
                return [f"no name for {row['primary']}, not made"]
            done += [
                f"no name for {c}, secondary left out"
                for c in row["secondary"]
                if c not in names
            ]
            done.append("made" if meta is None else "made again, had no person's tag")
            if dry_run:
                return done
            meta = make_meta(row, names)
        parsed = name_fields(audio.name)
        if parsed is None:
            done.append("name not understood, no site or recording")
        else:
            add_name_fields(meta, row, *parsed)
        if json.dumps(meta) == before:
            done.append("already done")
            return done
        if not any(d.startswith("made") for d in done):
            done.append("site or recording added")
        if not dry_run:
            write_meta(txt, meta)
        return done
    except Exception:
        logging.exception("Failed on %s", audio)
        return ["failed"]


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument("dir", type=Path, help="tier1 folder")
    parser.add_argument(
        "--folders", nargs="+", default=["Train_001", "Train_002", "Train_003"]
    )
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="Count, write nothing")
    args = parser.parse_args()

    work = functools.partial(process, names=load_names(), dry_run=args.dry_run)
    found = failed = 0
    with multiprocessing.Pool(args.processes) as pool:
        for name in args.folders:
            folder = args.dir / name
            rows = read_rows(folder)
            if rows is None:
                continue
            found += 1
            counts = Counter()
            for i, done in enumerate(pool.imap_unordered(work, rows, chunksize=8), 1):
                counts.update(done)
                if i % 5000 == 0:
                    logging.info("%s: %s / %s", name, i, len(rows))
            in_csv = {r["audio"] for r in rows}
            extra = sum(
                f not in in_csv for f in (folder / "train_audio").rglob("*.flac")
            )
            if extra:
                counts["audio but not in the csv, not used"] = extra
            failed += counts["failed"]
            for what, n in sorted(counts.items()):
                logging.info("%s: %s %s", name, n, what)
    if args.dry_run:
        logging.info("Dry run, nothing written")
    if not found:
        sys.exit(f"No folder with a csv in {args.dir}")
    if failed:
        logging.error("%s clips failed, see above", failed)


if __name__ == "__main__":
    main()
