"""Label clips by the folder they are in, <dir>/<label>/*.wav e.g. the Kaggle
animal sounds, after addtracks.py has made their metadata. See
OtherDatasetsTagging.md.

    python3 addtracks.py <dir> --no-birdnet --no-perch --no-cacophony
    python3 scripts/label_folders.py <dir>
    python3 addtracks.py <dir> --no-birdnet --no-perch --no-cacophony

Every track without a person's tag is tagged with the label. A clip addtracks.py
found no track in, e.g. a steady sound, gets one from its first to its last
sound, the second addtracks.py run adds that track's loudness. Ids become
<name>-<folder>-<file>, as addtracks.py's are only the file's name, which other
folders can have too. Safe to run again.

The label is the folder's name in lower case, used when birdsconfig.py has it as
noise, animal or human, or it's in LABELS. Clips in other folders aren't tagged
so build.py drops them.
"""

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from birdsconfig import EXCLUDED_LABELS, RELABEL_MAP  # noqa: E402
from soundata_download import GROUPS, sound_span  # noqa: E402

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
# folder: label, for ones that aren't noise, animal or human
LABELS = {
    "rooster": "rooster",
    "chicken": "rooster",
    "hen": "rooster",
    "insect": "insect",
    "insects": "insect",
    "crickets": "insect",
}


def folder_label(folder):
    name = folder.lower()
    if name in EXCLUDED_LABELS:
        return None
    if name in LABELS:
        return LABELS[name]
    return name if name in GROUPS or RELABEL_MAP.get(name) in GROUPS else None


def label_clip(audio, label, clip_id):
    """Tags the clip's tracks, returns what was done"""
    txt = audio.with_suffix(".txt")
    if not txt.exists():
        return "no metadata, addtracks.py failed on it"
    with open(txt) as f:
        meta = json.load(f)
    before = json.dumps(meta)
    meta["id"] = clip_id
    done = "tagged"
    tracks = meta.setdefault("Tracks", [])
    if not tracks:
        start, end, _ = sound_span(audio)
        if start is None:
            return "silent, not used"
        tracks.append(
            {"id": 1, "start": round(start, 3), "end": round(end, 3), "automatic": False}
        )
        # so addtracks.py adds the new track's loudness
        meta.pop("rms_version", None)
        done = "tagged, no track found so given one"
    for track in tracks:
        tags = track.setdefault("tags", [])
        if all(t.get("automatic") for t in tags):
            tags.append({"what": label, "automatic": False})
    if json.dumps(meta) == before:
        return "already done"
    with open(txt, "w") as f:
        json.dump(meta, f, indent=4)
    return done


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument("dir", type=Path, help="Folder of label folders")
    parser.add_argument("--name", default="animal-sounds", help="Start of the clips' ids")
    args = parser.parse_args()

    folders = sorted(d for d in args.dir.iterdir() if d.is_dir())
    if not folders:
        sys.exit(f"No label folders in {args.dir}")
    unused = {}
    for folder in folders:
        clips = sorted(f for f in folder.rglob("*") if f.suffix.lower() in AUDIO_EXTS)
        label = folder_label(folder.name)
        if label is None:
            unused[folder.name] = len(clips)
            continue
        counts = Counter()
        for audio in clips:
            clip = "-".join(audio.relative_to(args.dir).with_suffix("").parts)
            try:
                counts[label_clip(audio, label, f"{args.name}-{clip}")] += 1
            except Exception:
                logging.exception("Could not label %s", audio)
                counts["failed"] += 1
        logging.info("%s -> %s: %s", folder.name, label, dict(counts))
    logging.info("Folders not used, no label for them: %s", unused)


if __name__ == "__main__":
    main()
