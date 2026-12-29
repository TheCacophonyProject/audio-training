"""Make extra noise tfrecords from tracks that only have automatic tags, all
saying noise, for recordings already in an existing build's split.

A track is used when:
  - it has no human tags
  - Master says noise and no automatic tag (e.g. efficientnetv2bm-kokako)
    says morepork, other automatic tags are ignored
  - Master's noise confidence is at least --min-confidence
  - it doesn't overlap a track that has any non noise tag (human or
    automatic) or no tags
Then each of its samples is dropped if any birdnet detection of at least
--birdnet-conf overlaps it. BirdNET 3.0's classes are all animals (birds,
insects, frogs, mammals e.g. cattle ...) apart from a few trees, which it can
only hear as wind in their leaves, so those (BIRDNET_PLANTS) are left as noise. Recordings without birdnet results are skipped
unless --allow-no-birdnet.

With --signal-check a sample is also dropped if identifytracks.signal_noise
finds a call-like signal in it: a box inside --signal-freq, at least
--signal-min-length long and --signal-min-strength dB above the background.
BirdNET misses faint and NZ-only calls, and these are the samples that teach
the model that a quiet bird is noise. The saved signals (addtracks.py,
signal_version 2, with strengths) are used, a recording without them is
skipped, none of its samples are used (run addtracks.py --no-birdnet
--no-perch --no-cacophony on it first). --signal-csv lists the dropped samples
to listen to.

With --probe-csv (scripts/probe_auto_noise.py's output, made from a
--per-recording 0 --samples-csv run) a sample is also dropped if the probe's
top bird score is at least --probe-bird or its insect score at least
--probe-insect. Master tags most insects and many quiet birds as noise and
birdnet doesn't know NZ crickets / weta. Samples the csv doesn't have (e.g.
splits that weren't scored) are kept and counted.

Then --per-recording (default 1) random samples are kept per recording so a
few recordings with lots of noise tracks don't dominate.

Recordings stay in the split (train / validation / test) they are in the
split file. Recordings not in it (e.g. a new download of automatically tagged
recordings) go to the split of the split file recordings with the same split
key (site / device, utils.split_key), the most held out if several, so no
noise comes from another split's sites. Recordings with a new key are split
by build.py's split_randomly: random new keys go to validation and test until
each has --val-share and --test-share of all the samples, counting what the
split file and --test-devices already give it, the rest to train. The records
go to <training dir>/auto-noise/<split> with the build's labels and config,
so add <training dir>/auto-noise to train.sh's --noise-dirs. It's beside
<training dir>/noise, not in it, so rebuilding the noise doesn't touch it.

python3 scripts/build_auto_noise.py -d /data/audio-data/cacophony /data/new-noise-meta \\
    /data2/audio-training/audio-training/training-data
"""

import argparse
import copy
import csv
import json
import logging
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import build  # noqa: E402
from audiodataset import AudioDataset, Config, Recording, load_metadata  # noqa: E402
from audiowriter import create_tf_records  # noqa: E402
from birdnetcompare import use_track_birdnet  # noqa: E402
from birdsconfig import RELABEL_MAP  # noqa: E402
from utils import prefixed_id, split_key  # noqa: E402

AUTO_DIR = "auto-noise"
MOREPORK = {"morepork", "morepo2"}
MASTER = "Master"
# Summit Road A213, the site we judge night false positives on, never trained on
SUMMIT_ROAD_DEVICES = [3267]
AUDIO_EXT = (".m4a", ".wav", ".mp3", ".flac")
# NOISE_LABELS the build relabels to noise that usually have birds in them, not
# used as automatic noise
NOISY_BIRD_LABELS = {"chirping_birds", "forest", "rainforest"}


# BirdNET 3.0's plant classes (scientific names), wind in their leaves is noise
BIRDNET_PLANTS = {
    "Fagus grandifolia",
    "Populus tremuloides",
    "Quercus montana",
    "Quercus rubra",
    "Tsuga canadensis",
    "Vaccinium floribundum",
}

KIND_NAMES = {
    "auto": "automatic noise, candidates",
    "noise": "human noise (already in the build)",
    "other": "birds, untagged or Master not noise",
    "morepork": "Master noise but an automatic morepork",
    "low": "Master noise below --min-confidence",
}


def is_noise(what):
    """A tag the build trains as noise (RELABEL_MAP, e.g. wind, rain, static),
    except the NOISE_LABELS that are likely to have birds in them"""
    return what not in NOISY_BIRD_LABELS and RELABEL_MAP.get(what, what) == "noise"


def track_kind(track, min_confidence):
    """'auto' an automatic only track we can use, 'noise' a human noise only
    track, 'other' anything else (human birds, untagged, not Master noise),
    'morepork' an automatic morepork. Master takes kokako's tag when it names
    a species (except morepork) so Master noise means kokako heard no bird"""
    tags = track.get("tags", [])
    human = [t for t in tags if not t.get("automatic") and not t.get("secondary")]
    if human:
        return "noise" if all(is_noise(t.get("what")) for t in human) else "other"
    auto = [t for t in tags if t.get("automatic")]
    # a track has at most one Master tag
    master = next((t for t in auto if t.get("model") == MASTER), None)
    if master is None or not is_noise(master.get("what")):
        return "other"
    if any(t.get("what") in MOREPORK for t in auto):
        return "morepork"
    if (master.get("confidence") or 0) < min_confidence:
        return "low"
    return "auto"


def overlaps(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


# the spans of a recording's non noise tracks, kept in the candidate metadata so
# each sample's window can be checked against them
BLOCKED_KEY = "auto_noise_blocked"


def non_noise_spans(meta, min_confidence):
    """(start, end) of every track that isn't noise (anything but automatic or
    human noise: human tagged birds and people, Master not noise, untagged, an
    automatic morepork, low confidence Master noise)"""
    tracks = meta.get("Tracks") or meta.get("tracks") or []
    return [
        (float(t.get("start", 0)), float(t.get("end", 0)))
        for t in tracks
        if track_kind(t, min_confidence) not in ("auto", "noise")
    ]


def auto_tracks(meta, min_confidence, counts):
    tracks = meta.get("Tracks") or meta.get("tracks") or []
    kinds = [track_kind(t, min_confidence) for t in tracks]
    keep = []
    for t, kind in zip(tracks, kinds):
        counts[f"tracks: {KIND_NAMES[kind]}"] += 1
        if kind != "auto":
            continue
        if any(
            k not in ("auto", "noise") and o is not t and overlaps(t, o)
            for o, k in zip(tracks, kinds)
        ):
            counts["automatic noise tracks: overlap a non noise track, dropped"] += 1
            continue
        t = copy.deepcopy(t)
        # the automatic noise tags as the track's label so Recording keeps it
        t["tags"] = [{"what": "noise", "automatic": False}]
        keep.append(t)
    return keep


def recording_signals(rec):
    """[start, end, min freq, max freq, strength] boxes from
    identifytracks.signal_noise saved by addtracks.py, None if the recording
    has none with strengths (signal_version 2)"""
    meta = rec.metadata
    if meta.get("signal_version", 0) >= 2 and meta.get("signal") is not None:
        return meta["signal"]
    return None


def call_signals(signals, freq, min_length, min_strength):
    """The boxes that look like a call rather than noise: inside the bird
    frequency range, long enough not to be a speck and well above background.
    Wind and static are usually broadband, high or long and steady, so mostly
    fail the frequency check"""
    return [
        s
        for s in signals
        if s[2] >= freq[0]
        and s[3] <= freq[1]
        and s[1] - s[0] >= min_length
        and len(s) > 4
        and s[4] >= min_strength
    ]


def print_counts(counts, splits):
    """counts grouped by the section before the colon, in pipeline order"""
    order = ["recordings", "tracks", "automatic noise tracks", *splits]
    width = max(len(k) for k in counts)
    for section in order:
        rows = [(k, v) for k, v in counts.items() if k.split(":")[0] == section]
        if not rows:
            continue
        print()
        for k, v in sorted(rows):
            print(f"{k:{width}} {v:>8}")


def probe_key(recording_id, start):
    return (str(recording_id), f"{float(start):.2f}")


def load_probe_scores(path):
    """{(recording id, sample start): (probe top bird score, probe insect
    score)} from scripts/probe_auto_noise.py's csv. With its probe_scores
    column they are worked out from every class with probe_auto_noise's
    current NOT_BIRDS and INSECTS, so a fix there needs no new embedding"""
    from probe_auto_noise import INSECTS, NOT_BIRDS

    csv.field_size_limit(10**8)
    scores = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r.get("probe_scores"):
                bird = insect = 0.0
                for item in r["probe_scores"].split(";"):
                    label, score = item.rsplit(":", 1)
                    score = float(score)
                    if label in INSECTS:
                        insect = max(insect, score)
                    elif label not in NOT_BIRDS:
                        bird = max(bird, score)
            else:
                bird, insect = float(r["probe_bird_score"]), float(r["probe_insect"])
            scores[probe_key(r["recording_id"], r["start"])] = (bird, insect)
    logging.info("Loaded probe scores of %s samples from %s", len(scores), path)
    return scores


def write_samples_csv(path, datasets):
    """A row per kept sample, the windows the auto noise records are made of"""
    fields = ["split", "recording_id", "device_id", "file", "audio", "track_ids",
              "start", "end"]
    rows = 0
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for name, ds in datasets.items():
            for rec in ds.recs.values():
                for s in rec.samples:
                    writer.writerow(
                        dict(
                            split=name,
                            recording_id=rec.id,
                            device_id=rec.metadata.get("deviceId", ""),
                            file=str(Path(rec.filename).with_suffix(".txt")),
                            audio=str(rec.filename),
                            track_ids=" ".join(str(t) for t in s.track_ids or []),
                            start=round(s.start, 2),
                            end=round(s.end, 2),
                        )
                    )
                    rows += 1
    print("Wrote", rows, "samples to", path)


def load_config(meta):
    config = Config()
    for k, v in meta.items():
        if k in config.__dict__:
            setattr(config, k, v)
    # a build with --confirmed-tracks saves confirmed_tracks, then Recording
    # uses a recording's confirmed-tracks in place of its Tracks, which would
    # throw away the automatic noise tracks chosen here and use its human
    # tagged tracks (people, birds) instead
    config.confirmed_tracks = False
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("training_dir", help="The build's training-data dir")
    p.add_argument(
        "-d",
        "--dir",
        nargs="+",
        required=True,
        help="Metadata / audio dirs, the one build used and any new downloads",
    )
    p.add_argument(
        "--val-share",
        type=float,
        default=0.15,
        help="Validation's share of all the samples, new site / device keys are "
        "added to it until it has this (build.py VAL_PERCENT)",
    )
    p.add_argument(
        "--test-share",
        type=float,
        default=0.05,
        help="Test's share of all the samples, new site / device keys are added "
        "to it until it has this (build.py TEST_PERCENT)",
    )
    p.add_argument(
        "--test-devices",
        type=int,
        nargs="*",
        default=SUMMIT_ROAD_DEVICES,
        help="deviceIds whose recordings always go to test whatever the split "
        "file says, default Summit Road (A213)",
    )
    p.add_argument("--split-file", help="Default <training dir>/training-split.json")
    p.add_argument(
        "--min-confidence", type=float, default=0, help="Master noise confidence"
    )
    p.add_argument("--birdnet-conf", type=float, default=0.3)
    p.add_argument("--allow-no-birdnet", action="store_true")
    p.add_argument(
        "--per-recording",
        type=int,
        default=1,
        help="Random samples kept per recording after the birdnet check, 0 for all",
    )
    p.add_argument(
        "--signal-check",
        action="store_true",
        help="Drop samples with a call-like signal_noise signal, see the top",
    )
    p.add_argument(
        "--signal-freq",
        type=float,
        nargs=2,
        default=[500, 10000],
        help="A call's box must be inside this range, Hz",
    )
    p.add_argument("--signal-min-length", type=float, default=0.5, help="Seconds")
    p.add_argument(
        "--signal-min-strength", type=float, default=18, help="dB above background"
    )
    p.add_argument("--signal-csv", help="Write the samples the signal check drops")
    p.add_argument("--max-samples", type=int, help="Most samples per split, random")
    p.add_argument(
        "--keep-fraction",
        type=float,
        default=1.0,
        help="Random fraction of each split's samples to write, after every "
        "check, e.g. 0.3 instead of training with --auto-noise-fraction 0.3 so "
        "less is written and read",
    )
    p.add_argument(
        "--probe-csv",
        help="scripts/probe_auto_noise.py output, drop samples the probe says "
        "have a bird or an insect",
    )
    p.add_argument(
        "--probe-bird",
        type=float,
        default=0.2,
        help="With --probe-csv drop samples whose top probe bird score is at least this",
    )
    p.add_argument(
        "--probe-insect",
        type=float,
        default=0.15,
        help="With --probe-csv drop samples whose probe insect score is at least this",
    )
    p.add_argument(
        "--samples-csv",
        help="Write every kept sample (split, recording, start, end), also with "
        "--dry-run, e.g. for scripts/probe_auto_noise.py",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="Only print counts")
    a = p.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)

    training_dir = Path(a.training_dir)
    train_meta = json.load(open(training_dir / "training-meta.json"))
    labels = train_meta["primary_labels"]
    config = load_config(train_meta)
    split = json.load(open(a.split_file or training_dir / "training-split.json"))[
        "recs"
    ]
    rec_split = {str(r): name for name, recs in split.items() for r in recs}

    datasets = {name: AudioDataset(name, config) for name in split}
    counts = Counter()
    # a split key (site / device) in more than one split goes to the preferred
    # (lowest, most held out) one so new recordings never add to train from a
    # test device
    dataset_preference = {"test": 0, "validation": 1, "train": 2}
    key_split = {}
    candidates = []
    for f in sorted(f for d in a.dir for f in Path(d).glob("**/*.txt")):
        try:
            meta = load_metadata(f)
        except Exception:
            continue
        if not isinstance(meta, dict) or "id" not in meta:
            continue
        rec_id = str(prefixed_id(f, meta["id"]))
        key = split_key(f, meta)
        name = rec_split.get(rec_id)

        if name is not None:
            counts["recordings: in the split file"] += 1
            old = key_split.get(key)
            if old is None or dataset_preference[name] < dataset_preference[old]:
                key_split[key] = name
        else:
            counts["recordings: not in the split file"] += 1
        tracks = auto_tracks(meta, a.min_confidence, counts)
        if not tracks:
            continue
        # the tracks' own results (addtracks.py) if they all have them
        use_track_birdnet(meta)
        if "birdnet" not in meta and not a.allow_no_birdnet:
            counts["automatic noise tracks: no birdnet results, dropped"] += len(tracks)
            continue
        blocked = non_noise_spans(meta, a.min_confidence)
        meta = dict(meta)
        meta["Tracks"] = tracks
        meta[BLOCKED_KEY] = blocked
        meta.pop("tracks", None)
        candidates.append((f, meta, name, key))

    if not key_split:
        # every recording would be "new", keys from validation / test sites
        # included, so the split would put noise from held out sites in train
        sys.exit(
            "No recordings in the split file were found in --dir so every site / "
            "device would be new, validation and test sites included. Add the "
            "metadata dir the build used to -d (its recordings give each site's "
            "split)"
        )

    signal_rows = []
    probe_scores = load_probe_scores(a.probe_csv) if a.probe_csv else None

    def filter_samples(ds):
        """Makes the samples, drops those whose window overlaps a non noise
        track of the recording, those birdnet hears anything in and, with
        --signal-check, those with a call-like signal, then keeps
        --per-recording random ones per recording. Returns the numbers dropped
        for a non noise track, a bird, a signal and recordings without
        signals"""
        ds.load_samples()
        keep = []
        with_bird = 0
        with_signal = 0
        no_signals = 0
        near_track = 0
        for rec in ds.recs.values():
            # the recording's birdnet detections once, not per sample. Any
            # animal, not only birds, e.g. cattle in a Master noise track
            birds = [
                (d["start"], d["end"])
                for d in rec.metadata.get("birdnet") or []
                if d["confidence"] >= a.birdnet_conf
                and d.get("scientific_name") not in BIRDNET_PLANTS
            ]
            # a sample is a fixed length window around its track, so a short
            # noise track's sample can reach into a neighbouring bird or person
            # the track itself doesn't overlap
            blocked = rec.metadata.get(BLOCKED_KEY) or []
            samples = [
                s
                for s in rec.samples
                if not any(start < s.end and end > s.start for start, end in blocked)
            ]
            near_track += len(rec.samples) - len(samples)
            ok = [
                s
                for s in samples
                if not any(start < s.end and end > s.start for start, end in birds)
            ]
            with_bird += len(samples) - len(ok)
            if probe_scores is not None:
                clean = []
                for s in ok:
                    scores = probe_scores.get(probe_key(rec.id, s.start))
                    if scores is None:
                        probe_counts["not in --probe-csv, kept"] += 1
                        clean.append(s)
                    elif scores[0] >= a.probe_bird:
                        probe_counts["probe bird, dropped"] += 1
                    elif scores[1] >= a.probe_insect:
                        probe_counts["probe insect, dropped"] += 1
                    else:
                        clean.append(s)
                ok = clean
            if a.signal_check and ok:
                signals = recording_signals(rec)
                if signals is None:
                    # can't be checked so isn't used
                    no_signals += 1
                    continue
                calls = call_signals(
                    signals,
                    a.signal_freq,
                    a.signal_min_length,
                    a.signal_min_strength,
                )
                clean = []
                for s in ok:
                    hits = [c for c in calls if c[0] < s.end and c[1] > s.start]
                    if not hits:
                        clean.append(s)
                        continue
                    best = max(hits, key=lambda c: c[4])
                    signal_rows.append(
                        dict(
                            split=ds.name,
                            recording_id=rec.id,
                            file=str(rec.filename),
                            sample_start=round(s.start, 2),
                            sample_end=round(s.end, 2),
                            signals=len(hits),
                            signal_start=best[0],
                            signal_end=best[1],
                            signal_min_freq=best[2],
                            signal_max_freq=best[3],
                            signal_strength=best[4],
                        )
                    )
                with_signal += len(ok) - len(clean)
                ok = clean
            if a.per_recording and len(ok) > a.per_recording:
                ok = random.sample(ok, a.per_recording)
            keep.extend(ok)
        keep_only(ds, keep)
        return near_track, with_bird, with_signal, no_signals

    def keep_only(ds, keep):
        keep_ids = {id(s) for s in keep}
        for rec_id, rec in list(ds.recs.items()):
            rec.samples = [s for s in rec.samples if id(s) in keep_ids]
            if not rec.samples:
                del ds.recs[rec_id]
        ds.samples = [s for s in ds.samples if id(s) in keep_ids]

    test_devices = set(a.test_devices or [])
    # recordings whose site / device isn't in the split file, split below
    new_ds = AudioDataset("new", config)
    for f, meta, name, key in candidates:
        if meta.get("deviceId") in test_devices:
            if name != "test":
                counts["recordings: --test-devices, moved to test"] += 1
            name = "test"
        elif name is None:
            name = key_split.get(key)
            if name is not None:
                counts[f"recordings: site / device in the split file, to {name}"] += 1
        if name is None:
            target = new_ds
            counts["recordings: new site / device, split randomly"] += 1
        else:
            target = datasets[name]
        audio = next(
            (f.with_suffix(e) for e in AUDIO_EXT if f.with_suffix(e).exists()), None
        )
        if audio is None:
            logging.error("No audio for %s", f)
            continue
        target.add_recording(Recording(meta, audio, config, load_samples=False))
        counts[f"{target.name}: automatic noise tracks"] += len(meta["Tracks"])

    probe_counts = Counter()
    for name, ds in [*datasets.items(), ("new", new_ds)]:
        probe_counts.clear()
        near_track, with_bird, with_signal, no_signals = filter_samples(ds)
        for k, v in probe_counts.items():
            counts[f"{name}: samples {k}"] = v
        counts[f"{name}: samples overlapping a non noise track, dropped"] = near_track
        counts[f"{name}: samples birdnet hears something in, dropped"] = with_bird
        if a.signal_check:
            counts[f"{name}: samples with a call-like signal, dropped"] = with_signal
            counts[f"{name}: recordings without saved signals, skipped"] = no_signals
    if a.signal_csv and signal_rows:
        with open(a.signal_csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(signal_rows[0]))
            writer.writeheader()
            writer.writerows(signal_rows)
        print("Wrote", len(signal_rows), "signal dropped samples to", a.signal_csv)
    new_samples = {id(s) for s in new_ds.samples}
    if new_ds.samples:
        # build.py's split, counting what the split file and --test-devices
        # already give each split, every sample is the noise label
        build.VAL_PERCENT = a.val_share
        build.TEST_PERCENT = a.test_share
        build.split_randomly(new_ds, datasets=list(datasets.values()))
    counts["new: samples"] = len(new_samples)

    for name, ds in datasets.items():
        if a.keep_fraction < 1 and ds.samples:
            keep_only(
                ds,
                random.sample(ds.samples, max(1, round(len(ds.samples) * a.keep_fraction))),
            )
        if a.max_samples and len(ds.samples) > a.max_samples:
            keep_only(ds, random.sample(ds.samples, a.max_samples))
        from_new = [s for s in ds.samples if id(s) in new_samples]
        counts[f"{name}: samples written"] = len(ds.samples)
        counts[f"{name}: samples written, from new sites"] = len(from_new)
        counts[f"{name}: recordings"] = len(ds.recs)
        counts[f"{name}: new site bins"] = len({s.bin_id for s in from_new})

    print_counts(counts, [*datasets, "new"])
    if a.samples_csv:
        write_samples_csv(a.samples_csv, datasets)
    if a.dry_run:
        return
    out = training_dir / AUTO_DIR
    for name, ds in datasets.items():
        if ds.samples:
            create_tf_records(ds, out / name, labels, num_shards=100)
    with open(out / "auto-noise-meta.json", "w") as fh:
        json.dump({"args": vars(a), "counts": counts}, fh, indent=4)
    print("Wrote", out)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    main()
