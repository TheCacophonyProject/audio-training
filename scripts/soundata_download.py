"""Download ESC-50 and UrbanSound8K with soundata, and write a cacophony style
metadata .txt next to each clip we have a label for, so addtracks.py and
build.py can make a dataset of them. See OtherDatasetsTagging.md.

    pip install soundata "librosa>=0.10,<1.0"
    python3 scripts/soundata_download.py /data/audio-data/other-datasets/soundata
    python3 scripts/soundata_download.py <dir> --datasets esc50

Each dataset goes in its own folder of dir, its clips in <dataset>/audio. Every
file is checked against soundata's checksums, a dataset that is already there
and correct isn't downloaded again. UrbanSound8K is a 6GB download and needs
about 14GB free while it unpacks, ESC-50 0.6GB and 1.5GB.

A clip's metadata has one track with its label, from the first to the last sound
in the clip, as short sounds are padded with silence. Its stationId is the
Freesound recording it was cut from, so build.py keeps clips of a recording in
the same one of train, validation and test. Clips with no label of ours (LABELS)
get no metadata. Existing metadata is kept, as addtracks.py adds to it, unless
--overwrite-metadata.

Both are for non commercial use only, with attribution (CC BY-NC).
"""

import argparse
import json
import logging
import shutil
import sys
import urllib.request  # noqa: F401 soundata uses it without importing it
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from birdsconfig import RELABEL_MAP  # noqa: E402

# the dataset's label: ours, None for clips not to use. Labels that aren't here
# are used as they are when birdsconfig.py has them as noise, animal or human
LABELS = {
    "esc50": {
        "hen": "rooster",
        "rooster": "rooster",
        "crickets": "insect",
        "insects": "insect",
        # birds, some may be ones we train
        "chirping_birds": None,
        "crow": None,
        # never trained (birdsconfig.EXCLUDED_LABELS)
        "frog": None,
    },
    "urbansound8k": {
        # often has singing, so neither noise nor human
        "street_music": None,
    },
}
GROUPS = {"noise", "animal", "human"}
# GB free needed to download and unpack
SPACE_NEEDED = {"esc50": 1.5, "urbansound8k": 14}
# amplitude over which a clip isn't silent, the padding is all zeros
SILENCE = 1e-4


def our_label(dataset, label):
    if label in LABELS[dataset]:
        return LABELS[dataset][label]
    return label if RELABEL_MAP.get(label) in GROUPS else None


def is_valid(data):
    """Whether every file of the dataset is there with the right checksum"""
    try:
        missing, invalid = data.validate(verbose=False)
    except FileNotFoundError:
        # not even soundata's index has been downloaded
        return False
    return not any(missing.values()) and not any(invalid.values())


def download(name, data, folder, keep_archive):
    from soundata.download_utils import md5

    if is_valid(data):
        logging.info("%s: already in %s", name, folder)
        return
    folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free / 1e9
    if free < SPACE_NEEDED[name]:
        sys.exit(f"{name} needs {SPACE_NEEDED[name]}GB free in {folder}, it has {free:.1f}GB")
    logging.info("%s: downloading into %s", name, folder)
    cleanup = not keep_archive
    try:
        data.download(cleanup=cleanup)
    except OSError:
        remote = data.remotes["all"]
        archive = folder / remote.filename
        # ESC-50 is a zip GitHub makes of the repository, which no longer has the
        # checksum soundata expects. Its files are all checked below. Other
        # errors, and UrbanSound8K's fixed archive, are real failures
        if name != "esc50" or not archive.exists() or md5(archive) == remote.checksum:
            if archive.exists():
                logging.error("%s: delete %s before trying again if it is incomplete", name, archive)
            raise
        logging.warning(
            "%s: %s isn't the archive soundata expects, checking its files instead",
            name,
            archive.name,
        )
        remote.checksum = md5(archive)
        data.download(cleanup=cleanup)
    if not is_valid(data):
        sys.exit(f"{name}: files in {folder} are missing or have the wrong checksum")
    logging.info("%s: all files have the right checksum", name)


def sound_span(audio_path):
    """(start, end, duration) seconds of the clip's sound without the silence
    before and after it, start is None if it is all silent"""
    y, sr = sf.read(audio_path, always_2d=True)
    loud = np.flatnonzero(np.abs(y).max(axis=1) > SILENCE)
    duration = len(y) / sr
    if len(loud) == 0:
        return None, None, duration
    return loud[0] / sr, (loud[-1] + 1) / sr, duration


def clip_details(name, clip):
    """(the dataset's label, Freesound id) of a clip"""
    if name == "esc50":
        return clip.category, clip.src_file
    return clip.class_label, clip.freesound_id


def write_metadata(name, data, overwrite):
    counts = Counter()
    skipped = Counter()
    kept = silent = 0
    for clip_id, clip in data.load_clips().items():
        label, freesound_id = clip_details(name, clip)
        what = our_label(name, label)
        if what is None:
            skipped[label] += 1
            continue
        txt = Path(clip.audio_path).with_suffix(".txt")
        if txt.exists() and not overwrite:
            kept += 1
            continue
        start, end, duration = sound_span(clip.audio_path)
        if start is None:
            silent += 1
            continue
        meta = {
            "id": f"{name}-{clip_id}",
            # both datasets are cut from Freesound recordings
            "stationId": f"freesound-{freesound_id}",
            "duration": round(duration, 3),
            "additionalMetadata": {
                "source": name,
                "label": label,
                "fold": clip.fold,
                "freesound-id": freesound_id,
                "licence": "CC BY-NC",
            },
            "Tracks": [
                {
                    "id": 1,
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "automatic": False,
                    "tags": [{"what": what, "automatic": False}],
                }
            ],
        }
        with open(txt, "w") as f:
            json.dump(meta, f, indent=4)
        counts[what] += 1
    logging.info("%s: wrote metadata of %s clips %s", name, sum(counts.values()), dict(counts))
    logging.info("%s: clips not used %s", name, dict(skipped))
    if kept:
        logging.info("%s: kept the metadata %s clips already had", name, kept)
    if silent:
        logging.info("%s: %s silent clips not used", name, silent)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument("dir", type=Path, help="Folder to put a folder per dataset in")
    parser.add_argument(
        "--datasets", nargs="+", choices=sorted(LABELS), default=sorted(LABELS)
    )
    parser.add_argument(
        "--keep-archive", action="store_true", help="Keep the zip / tar after unpacking it"
    )
    parser.add_argument(
        "--overwrite-metadata",
        action="store_true",
        help="Write every clip's metadata again, losing what addtracks.py added",
    )
    args = parser.parse_args()
    try:
        import soundata
    except ModuleNotFoundError:
        sys.exit('Needs soundata: pip install soundata "librosa>=0.10,<1.0"')

    for name in args.datasets:
        folder = args.dir.expanduser().resolve() / name
        data = soundata.initialize(name, data_home=str(folder))
        download(name, data, folder, args.keep_archive)
        write_metadata(name, data, args.overwrite_metadata)
        print(f"{name}: {folder / 'audio'}")


if __name__ == "__main__":
    main()
