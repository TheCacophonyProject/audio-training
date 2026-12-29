# Build a segment dataset for training.
# Segment headers will be extracted from a track database and balanced
# according to class. Some filtering occurs at this stage as well, for example
# tracks with low confidence are excluded.

import argparse
import os
import random
import datetime
import logging
import pickle
import pytz
import json
from dateutil.parser import parse as parse_date
import sys

# from config.config import Config
import numpy as np

from utils import recording_day
from audiodataset import (
    AudioDataset,
    RELABEL,
    Track,
    AudioSample,
    CONFIRMED_KEY,
    Config,
    LOW_SAMPLES_LABELS as dataset_low_samples,
)
from audiowriter import create_tf_records
import warnings
import math
from pathlib import Path
from collections import Counter
import soundfile as sf

# warnings.filterwarnings("ignore")
# remove librosa pysound warnings
# tensorflow stealing my log handler
root_logger = logging.getLogger()
for handler in root_logger.handlers:
    if isinstance(handler, logging.StreamHandler) and handler.stream == sys.stderr:
        root_logger.removeHandler(handler)

MAX_TEST_BINS = None
MAX_TEST_SAMPLES = None
MIN_SAMPLES = 1
MIN_BINS = 1
LOW_SAMPLES_LABELS = ["bittern"]
VAL_PERCENT = 0.15
TEST_PERCENT = 0.05
# recordings left out of the dataset, matched on the metadata "id" (tier1 clips
# get their recording id there from scripts/tier1_add_meta.py)
IGNORE_REC_IDS = {
    # tier1 Train_001, clipped in two batches whose clip numbers clash. The
    # batches overlap in time (281-336s) with conflicting labels
    "BC110_BIRP_111006_082906",
    # tier1 Train_001, two batches with clashing clip numbers, so rec_id +
    # track id isn't unique
    "CG25_BIRP_131121_085925",
}


def get_test_recorder(dataset, test_clips, after_date):
    # load test set camera from tst_clip ids and all clips after a date
    test_c = Recorder("Test-Set-Camera")
    test_samples = [
        sample
        for sample in dataset.samples
        if sample.clip_id in test_clips
        or after_date is not None
        and sample.start_time.replace(tzinfo=pytz.utc) > after_date
    ]
    for sample in test_samples:
        dataset.remove_sample(sample)
        test_c.add_sample(sample)
    return test_c


def split_by_file(dataset, split, test_clips=[], no_test=False):
    split_by_ds = split["recs"]
    datasets = []
    for name in ["train", "validation", "test"]:
        split_clips = split_by_ds[name]
        ds = AudioDataset(name, dataset.config)
        datasets.append(ds)
        logging.info("Loading %s using ids %s", name, split_clips)
        for clip_id in split_clips:
            if clip_id in dataset.recs:
                rec = dataset.recs[clip_id]
                ds.add_recording(rec)
                dataset.remove_rec(clip_id)

    return datasets


# a bin that would take validation or test past this many times the label's
# sample target is skipped and left for later sets, so one large recording or
# site can't take most of a rare label
SPLIT_OVERSHOOT = 1.5
# a bin taken for one label also moves every other label in it, it can only go
# to validation or test if each of those stays within this many times its own
# target there
COLLATERAL_OVERSHOOT = 1.0
# a bin (site or station) with more than this share of a label's samples, for
# labels with at least LARGE_BIN_MIN_SAMPLES, is split into recording + day bins
# so it can be spread over the sets
LARGE_BIN_SHARE = 0.25
LARGE_BIN_MIN_SAMPLES = 100


def take_bins(
    bins,
    label_counts,
    sample_target,
    bin_target,
    best_fit=False,
    keep=1,
    count=0,
    have=0,
    max_bins=None,
    allowed=None,
):
    """Bins for validation or test from the shuffled bins until the set has
    sample_target of the label's samples and bin_target bins, count and have
    are the samples and bins it already has. A bin that would take the set
    past SPLIT_OVERSHOOT times sample_target, or that allowed rejects, is
    skipped and left for later sets, e.g. a rare label with one 100 sample
    recording and some 10 sample ones gets 10 sample ones in validation. Bins
    are taken in their shuffled order, or with best_fit (labels with few bins)
    the one bringing the set closest to sample_target, ties in shuffled order.
    If the set has no bins and every allowed bin is too big it gets the
    smallest, so each set has the label when there are enough bins e.g. 40,
    40, 40 is one each. keep bins are always left for train, at most max_bins
    are taken"""
    taken = []
    left = [b for b in bins if allowed is None or allowed(b)]
    # bins allowed rejects still count towards what train keeps
    spare = len(bins) - len(left)
    while len(left) + spare > keep and left:
        if max_bins is not None and len(taken) >= max_bins:
            break
        have_bins = have + len(taken)
        if count >= sample_target and have_bins >= bin_target:
            break
        fits = [
            b
            for b in left
            if count + label_counts[b] <= sample_target * SPLIT_OVERSHOOT
        ]
        if not fits:
            if have_bins == 0 and sample_target > 0:
                fits = [min(left, key=lambda b: label_counts[b])]
            else:
                break
        if best_fit:

            def miss(b):
                return abs(sample_target - count - label_counts[b])

            b = min(fits, key=miss)
            # stop once another bin would only move the set further from target
            if have_bins >= bin_target and miss(b) >= abs(sample_target - count):
                break
        else:
            b = fits[0]
        taken.append(b)
        left.remove(b)
        count += label_counts[b]
    return taken


def bin_label_counts(samples):
    # {bin id: Counter of label: samples}, every sample's bin is in it
    bins = {}
    for s in samples:
        counts = bins.setdefault(s.bin_id, Counter())
        for label in set(s.tags):
            counts[label] += 1
    return bins


def split_large_bins(samples, rec_by_id):
    """Re-bins samples of a bin with more than LARGE_BIN_SHARE of a label's
    samples (labels with at least LARGE_BIN_MIN_SAMPLES) by recording and day,
    so a station with most of a label can be spread over the sets. A
    recording's samples still share a bin"""
    bins = bin_label_counts(samples)
    totals = Counter()
    for counts in bins.values():
        totals.update(counts)
    large = {}
    for b, counts in bins.items():
        for label, n in counts.items():
            if (
                totals[label] >= LARGE_BIN_MIN_SAMPLES
                and n > LARGE_BIN_SHARE * totals[label]
            ):
                large.setdefault(b, []).append(f"{label} {n}/{totals[label]}")
    for b, why in sorted(large.items()):
        logging.info(
            "Splitting large bin %s by recording and day, has %s", b, ", ".join(why)
        )
    if not large:
        return
    for s in samples:
        if s.bin_id in large:
            s.bin_id = recording_day_bin(s, rec_by_id)


def recording_day_bin(sample, rec_by_id):
    """The sample's bin split by its recording and day, as split_large_bins
    does"""
    rec = rec_by_id[sample.rec_id]
    when = rec.metadata.get("rec_datetime") or rec.metadata.get("recordingDateTime")
    day = recording_day(when) if when else ""
    return f"{sample.bin_id}-rec:{sample.rec_id}-day:{day}"


def split_held_out(dataset, split):
    """Every recording to train except those a split file (an earlier build's
    training-split.json) has in validation or test, or that share a split key
    (station, site...) with one it has there, which are left out. For data
    only added to training, e.g. auto tagged recordings (--auto-tags only),
    so nothing held out by the main build gets into training"""
    recs = split["recs"]
    held = {str(r): name for name in ("validation", "test") for r in recs.get(name, [])}
    in_train = {str(r) for r in recs.get("train", [])}
    held_keys = {
        r.split_key for r in dataset.recs.values() if str(r.id) in held and r.split_key
    }
    train = AudioDataset("train", dataset.config)
    train.enable_augmentation = True
    datasets = [
        train,
        AudioDataset("validation", dataset.config),
        AudioDataset("test", dataset.config),
    ]
    counts = Counter()
    for rec_id, rec in list(dataset.recs.items()):
        if str(rec_id) in held:
            counts[f"in split {held[str(rec_id)]}"] += 1
            continue
        if str(rec_id) not in in_train and rec.split_key in held_keys:
            counts["shares a validation / test split key"] += 1
            continue
        counts["train"] += 1
        train.add_recording(rec)
        dataset.remove_rec(rec_id)
    logging.info(
        "Held out split: %s validation / test split keys, recordings %s",
        len(held_keys),
        dict(counts),
    )
    return datasets


def rebin_split_bins(datasets, rest):
    """A split file only has recording ids, so a bin split_large_bins spread
    over the sets when it was made comes back as one bin in several sets.
    Re-bins those bins' samples by recording and day, in the sets and in rest
    (the recordings still to split), so each set keeps the file's recordings
    and no bin is in two sets"""
    where = {}
    for d in datasets:
        for s in d.samples:
            where.setdefault(s.bin_id, set()).add(d.name)
    shared = {b for b, names in where.items() if len(names) > 1}
    if not shared:
        return
    logging.info(
        "Re-binning %s bins the split file has in several sets by recording and "
        "day, e.g. %s",
        len(shared),
        sorted(shared)[:10],
    )
    rec_by_id = dict(rest.recs)
    for d in datasets:
        rec_by_id.update(d.recs)
    for samples in [d.samples for d in datasets] + [rest.samples]:
        for s in samples:
            if s.bin_id in shared:
                s.bin_id = recording_day_bin(s, rec_by_id)


def split_randomly(dataset, datasets=None, test_clips=[], no_test=False):
    """Splits the dataset's bins (split keys e.g. a station, see
    audiodataset.split_key) into train, validation and test so validation has
    about VAL_PERCENT and test TEST_PERCENT of each label's samples. A bin
    moves whole, all its samples go to one set. Labels are split rarest
    (fewest bins) first, each label's targets allow for what is already in
    the sets from earlier labels' bins and datasets given (split_by_file), and
    a bin only goes to validation or test if the other labels in it stay
    within COLLATERAL_OVERSHOOT of their targets there. Bins no label takes
    go to train"""
    if datasets is None:
        train = AudioDataset("train", dataset.config)
        train.enable_augmentation = True
        validation = AudioDataset("validation", dataset.config)
        test = AudioDataset("test", dataset.config)
        datasets = [train, validation, test]
    rec_by_id = dataset.recs
    samples = []
    for s in dataset.samples:
        if s.rec_id not in rec_by_id:
            logging.error("Could not find %s in dataset", s.rec_id)
            continue
        samples.append(s)
    split_large_bins(samples, rec_by_id)
    names = [d.name for d in datasets]
    by_name = dict(zip(names, datasets))
    bins = bin_label_counts(samples)

    # what the sets already have, e.g. from split_by_file. Bins they have keep
    # their samples together
    set_counts = {name: Counter() for name in names}
    set_bins = {name: Counter() for name in names}
    assigned = {}
    for d in datasets:
        for b, counts in bin_label_counts(d.samples).items():
            set_counts[d.name].update(counts)
            set_bins[d.name].update(counts.keys())
            assigned.setdefault(b, d.name)
    for b in bins:
        if b in assigned:
            set_counts[assigned[b]].update(bins[b])
            set_bins[assigned[b]].update(bins[b].keys())

    totals = Counter()
    label_bins = {}
    for name in names:
        totals.update(set_counts[name])
    for b, counts in bins.items():
        if b not in assigned:
            totals.update(counts)
        for label in counts:
            label_bins.setdefault(label, []).append(b)

    use_test = not no_test
    targets = {}
    for label, n in totals.items():
        total_bins = len(label_bins.get(label, []))
        min_samples = MIN_SAMPLES
        min_bins = MIN_BINS
        if label in LOW_SAMPLES_LABELS or total_bins < 20:
            min_bins = 1
            min_samples = 1
        if label in LOW_SAMPLES_LABELS:
            min_samples = 10
        val_samples = max(n * VAL_PERCENT, min_samples)
        test_samples = max(n * TEST_PERCENT, min_samples)
        if MAX_TEST_SAMPLES is not None:
            test_samples = min(MAX_TEST_SAMPLES, test_samples)
        val_bins = max(total_bins * VAL_PERCENT, min_bins)
        test_bins = max(total_bins * TEST_PERCENT, min_bins)
        if MAX_TEST_BINS is not None:
            test_bins = min(MAX_TEST_BINS, test_bins)
        targets[label] = {
            "validation": (val_samples, val_bins),
            "test": (test_samples, test_bins) if use_test else (0, 0),
            "bins": total_bins,
        }

    def collateral_ok(b, name, label):
        for other, n in bins[b].items():
            if other == label:
                continue
            cap = COLLATERAL_OVERSHOOT * targets[other][name][0]
            if set_counts[name][other] + n > cap:
                return False
        return True

    def assign(b, name):
        assigned[b] = name
        set_counts[name].update(bins[b])
        set_bins[name].update(bins[b].keys())

    # rarest first so rare labels pick their bins before common labels' bins
    # sweep them up, ties in name order
    order = sorted(label_bins, key=lambda l: (len(label_bins[l]), l))
    sets = [
        n for n in ("validation", "test") if n in by_name and (n != "test" or use_test)
    ]
    for label in order:
        candidates = sorted(b for b in label_bins[label] if b not in assigned)
        random.shuffle(candidates)
        own = {b: bins[b][label] for b in candidates}
        # with few bins the order matters a lot, so pick the bins that fit best
        best_fit = targets[label]["bins"] < 20
        # with few bins each set first takes one bin so validation can't use
        # up the small ones and leave test only big ones, then they top up
        rounds = [1, None] if best_fit else [None]
        for max_bins in rounds:
            for name in sets:
                sample_target, bin_target = targets[label][name]
                taken = take_bins(
                    [b for b in candidates if b not in assigned],
                    own,
                    sample_target,
                    bin_target,
                    best_fit,
                    count=set_counts[name][label],
                    have=set_bins[name][label],
                    max_bins=max_bins,
                    allowed=lambda b, name=name: collateral_ok(b, name, label),
                )
                for b in taken:
                    assign(b, name)
    for b in bins:
        if b not in assigned:
            assign(b, "train")

    for s in samples:
        by_name[assigned[s.bin_id]].add_sample(rec_by_id[s.rec_id], s)
    moved = set(map(id, samples))
    dataset.samples = [s for s in dataset.samples if id(s) not in moved]

    for label in order:
        counts = [set_counts[name][label] for name in names]
        logging.info(
            "%s: %s samples in %s bins, %s",
            label,
            totals[label],
            targets[label]["bins"],
            ", ".join(
                f"{name} {c}"
                + (
                    f" (target {targets[label][name][0]:.0f})"
                    if name in targets[label] and targets[label][name][0]
                    else ""
                )
                for name, c in zip(names, counts)
            ),
        )
        for name in sets:
            if targets[label][name][0] > 0 and not set_counts[name][label]:
                logging.warning(
                    "%s has no %s samples, it only has %s bins (recordings or sites)",
                    name,
                    label,
                    targets[label]["bins"],
                )
    return datasets


def dataset_from_signal(args):
    config = Config(**vars(args))

    signal_dir = Path(args.dir)
    sets = ["train", "validation", "test"]
    r_id = 0
    t_id = 0
    dataset_counts = {}
    datesets = []
    all_labels = set()
    for s in sets:
        print("calculating ", s)
        set_dir = signal_dir / s
        dataset = AudioDataset(s, config)
        dataset.load_meta(set_dir)
        for r in dataset.recs.values():
            r_id += 1
            r.id = r_id
            file_name = r.filename.stem
            label_i = file_name.rindex("-")
            label = file_name[:label_i]
            r.human_tags.add(label)
            tags = [{"automatic": False, "what": label}]
            t_id += 1
            t = Track(
                {"id": t_id, "start": 0, "end": None, "tags": tags}, r.filename, r.id, r
            )
            r.tracks.append(t)
            sample = AudioSample(r, r.human_tags, 0, None, [t.id], 1)
            r.samples = [sample]
            dataset.samples.extend(r.samples)
            dataset.labels.add(label)
        dataset.print_counts()
        dataset.print_sample_counts()
        datesets.append(dataset)
        all_labels.update(dataset.labels)
        l_counts = dataset.get_rec_counts()
        # human_counts = l_counts.get("human", [])
        # human_counts = len(human_counts)
        # recs_by_label = {}
        # to_delete = []
        # for r in dataset.recs:
        #
        #     tag = r.tracks[0].tag
        #     if tag not in ["bird", "human"]:
        #         to_delete.append(r)
        #         continue
        #     if tag not in recs_by_label:
        #         recs_by_label[tag] = []
        #     recs_by_label[tag].append(r)

        # bird_recs = recs_by_label.get("bird")
        # random.shuffle(bird_recs)
        # to_remove = bird_recs[human_counts:]
        # to_remove.extend(to_delete)
        # for rec in to_remove:
        #     dataset.remove_rec(rec)
        # just save birds and humans for now and make same count
        dataset.print_counts()
        dataset.print_sample_counts()

    all_labels = list(all_labels)
    all_labels.sort()
    # all_labels = ["bird", "human"]
    for dataset in datesets:
        dataset.labels = all_labels
        dir = signal_dir / "training-data" / dataset.name
        create_tf_records(dataset, dir, dataset.labels, num_shards=100)
        r_counts = dataset.get_rec_counts()
        for k, v in r_counts.items():
            r_counts[k] = len(v)

        dataset_counts[dataset.name] = {
            "rec_counts": r_counts,
            "sample_counts": dataset.get_counts(),
        }
    meta_filename = signal_dir / "training-data" / "training-meta.json"
    meta_data = {
        "labels": all_labels,
        "type": "audio",
        "counts": dataset_counts,
        "by_label": False,
        "relabbled": RELABEL,
    }
    meta_data.update(config.__dict__)

    with open(meta_filename, "w") as f:
        json.dump(meta_data, f, indent=4)


FILTER_COLUMNS = [
    "removed",
    "birdnet, no perch result",
    "birdnet only",
    "birdnet, perch unsure",
    "perch & birdnet disagrees",
    "birdnet hears overlapping track",
    "perch only",
    "non bird, no signal, perch flagged",
    "non bird, no signal, no perch result",
    "non bird, no signal, perch unsure",
    "non bird, no signal, perch agrees",
    "non bird, perch confident other",
]


def perch_details(row):
    return "doubt %s probe own prob %s knn agreement %s (perch says %s / %s)" % (
        row["doubt"],
        row["probe_own_prob"],
        row["knn_agreement"],
        row["probe_labels"] or "nothing",
        row["knn_label"],
    )


def perch_tags(row):
    # everything tagged in the track's perch window, its own and secondary
    # tags and those of entries of the recording overlapping it, joined with ;
    return set(row["window_label"].split(";"))


def probe_labels(row):
    # the labels the multi label probe predicts above their thresholds, saved
    # as label:prob joined with ;
    labels = {}
    for item in row["probe_labels"].split(";"):
        if item:
            label, prob = item.rsplit(":", 1)
            labels[label] = float(prob)
    return labels


def own_tags(row):
    # the track's primary and secondary tags, not those of overlapping entries
    return {t for t in (row["label"] + ";" + row["secondary_label"]).split(";") if t}


def perch_agrees(row, threshold):
    # the probe predicts at least one of the track's own primary or secondary
    # tags (not those of overlapping entries) above that label's threshold, or
    # the most common tag of its knn neighbours is one of them and at least
    # threshold of them have it. knn_agreement isn't used as it also counts
    # neighbours with the tags of overlapping entries
    own = own_tags(row)
    if own & probe_labels(row).keys():
        return True
    fraction = (
        float(row["knn_label_fraction"]) if row["knn_label_fraction"] != "" else 0
    )
    return row["knn_label"] in own and fraction >= threshold


def perch_confident_other(row, threshold):
    # the probe confidently predicts a label nothing in the window is tagged
    # with. Only for tracks with a label the probe was trained on (probe_own_prob
    # is set), as for rare labels it can only ever predict something else. As
    # labels are independent this alone may just be another bird, it's used
    # with flagged which says perch also doubts the track's own tags
    if row["probe_own_prob"] == "":
        return False
    tags = perch_tags(row)
    others = [p for label, p in probe_labels(row).items() if label not in tags]
    return max(others, default=0) >= threshold


def log_filter_outcomes(outcomes, unit, dry_run):
    logging.info(
        "%sPer label %s: %s",
        "DRY RUN, nothing removed. " if dry_run else "",
        unit,
        " / ".join(FILTER_COLUMNS),
    )
    totals = Counter()
    for label, counts in sorted(outcomes.items(), key=lambda kv: -sum(kv[1].values())):
        total = sum(counts.values())
        totals.update(counts)
        totals["total"] += total
        logging.info(
            "  %s (%s %s): %s",
            label,
            total,
            unit,
            " / ".join(
                f"{counts[c]} ({100 * counts[c] / total:.1f}%)" for c in FILTER_COLUMNS
            ),
        )
    if totals["total"]:
        logging.info(
            "  all (%s %s): %s",
            totals["total"],
            unit,
            " / ".join(
                f"{totals[c]} ({100 * totals[c] / totals['total']:.1f}%)"
                for c in FILTER_COLUMNS
            ),
        )


def non_bird_outcome(window, perch_rows, args):
    """window_outcome for --filter-non-bird labels e.g. frog and weta, which
    birdnet can't confirm. A clear signal stands in for birdnet finding the
    label and perch decides the rest"""
    flagged = any(p["flagged"] == "True" for p in perch_rows)
    agrees = any(perch_agrees(p, args.perch_agree_prob) for p in perch_rows)
    doubts = [
        float(p["doubt"])
        for p in perch_rows
        if p["doubt"] != "" and perch_confident_other(p, args.perch_remove_other_prob)
    ]
    # without signal data there is nothing to say the window is empty
    no_signal = window["signal_count"] != "" and not window["clear_signal"]
    if no_signal:
        if flagged:
            return "non bird, no signal, perch flagged", True
        if not perch_rows:
            return "non bird, no signal, no perch result", True
        if not agrees:
            return "non bird, no signal, perch unsure", False
        return "non bird, no signal, perch agrees", False
    if flagged and max(doubts, default=0) >= args.perch_remove_doubt:
        return "non bird, perch confident other", True
    if flagged:
        return "perch only", False
    return "kept", False


def check_secondary_tags(dataset, args):
    """Keeps a sample's secondary tags that birdnet detects (at least
    --birdnet-min-conf) for at least --secondary-min-overlap seconds of the
    sample's time span, the rest become soft tags as the bird may not be in
    the sample. Recordings without birdnet results only get soft tags"""
    from birdnetcompare import detection_taxon, load_taxonomy

    taxonomy = load_taxonomy(Path(__file__).parent / "eBird_taxonomy_v2024.csv")
    counts = {}

    def clip_detections(clip):
        detections = []
        for d in clip.metadata.get("birdnet") or []:
            if d["confidence"] < args.birdnet_min_conf:
                continue
            taxon = detection_taxon(d, taxonomy)
            if taxon is None:
                continue
            code = taxon["code"]
            detections.append((d["start"], d["end"], RELABEL.get(code, code)))
        return detections

    for r in dataset.recs.values():
        samples = [s for s in r.samples if s.secondary_tags or s.soft_tags]
        if not samples:
            continue
        # a merged recording's samples are in their own track's clip, whose
        # birdnet results are in that clip's file times like the sample
        tracks = {str(t.id): t for t in r.tracks}
        by_clip = {}
        for s in samples:
            t = tracks.get(str(s.track_ids[-1]))
            clip = t.rec if t is not None and t.rec is not None else r
            if clip not in by_clip:
                by_clip[clip] = clip_detections(clip)
            detections = by_clip[clip]
            # rechecks from scratch if run again
            tags = set(s.secondary_tags) | set(s.soft_tags)
            found = {
                code
                for start, end, code in detections
                if code in tags
                and min(end, s.end) - max(start, s.start) >= args.secondary_min_overlap
            }
            s.secondary_tags = sorted(tags & found)
            s.soft_tags = sorted(tags - found)
            for tag in s.secondary_tags:
                counts.setdefault(tag, Counter())["secondary"] += 1
            for tag in s.soft_tags:
                counts.setdefault(tag, Counter())["soft"] += 1
    logging.info(
        "Sample secondary tags birdnet finds in the sample (secondary) / doesn't (soft)"
    )
    for tag, c in sorted(counts.items(), key=lambda kv: -sum(kv[1].values())):
        logging.info("  %s: %s / %s", tag, c["secondary"], c["soft"])


def window_outcome(window, perch_rows, args, tags=()):
    """What filter_bird_windows does with one birdnet window of a track.
    Returns the outcome and whether to remove the window"""
    from birdnetcompare import MATCH, NO_BIRD, NON_BIRD_TAG, RELATED

    status = window["status"]
    if status == NON_BIRD_TAG and set(tags) & set(args.filter_non_bird or []):
        return non_bird_outcome(window, perch_rows, args)
    no_birdnet = status == NO_BIRD and not window["clear_signal"]
    flagged = any(p["flagged"] == "True" for p in perch_rows)
    agrees = any(perch_agrees(p, args.perch_agree_prob) for p in perch_rows)
    birdnet_disagrees = status not in (MATCH, RELATED, NON_BIRD_TAG)
    # doubt alone may just be perch being unsure, also need it to be
    # confident the track is something else
    doubts = [
        float(p["doubt"])
        for p in perch_rows
        if p["doubt"] != "" and perch_confident_other(p, args.perch_remove_other_prob)
    ]
    if no_birdnet:
        if flagged:
            return "removed", True
        if not perch_rows:
            return "birdnet, no perch result", True
        if not agrees:
            return "birdnet, perch unsure", False
        return "birdnet only", False
    if (
        flagged
        and birdnet_disagrees
        and max(doubts, default=0) >= args.perch_remove_doubt
    ):
        return "perch & birdnet disagrees", True
    if window.get("birdnet_overlap_match"):
        # kept, birdnet only found a tag of a track overlapping the window so
        # may just be hearing the louder bird rather than disagreeing
        return "birdnet hears overlapping track", False
    if flagged:
        return "perch only", False
    return "kept", False


def clip_tracks_of(rec):
    """{clip recording: its tracks} for rec, in track order. A merged recording
    (e.g. tier1 clips of one recording) has tracks from several clips, each with
    its own file, metadata and birdnet results, otherwise it is just rec"""
    clips = {}
    for t in rec.tracks:
        clips.setdefault(t.rec if t.rec is not None else rec, []).append(t)
    return clips


def overlap_key(track_id, start, end):
    # an overlap section of a track, rounded so the same section from
    # different samples matches
    return (str(track_id), round(float(start), 3), round(float(end), 3))


def drop_removed_overlaps(sample, rejected, tracks):
    """Drops overlapping tracks from sample whose overlap section in it
    (sample.overlaps, in the track's own file times) the birdnet / perch rules
    rejected for that track, and rebuilds the sample's labels, text tags,
    secondary tags and frequency from the tracks left, so a label stays if the
    sample's own track or a kept overlapping track has it. rejected is a set of
    overlap_key. Returns the labels the sample lost"""
    own = tracks.get(str(sample.track_ids[-1]))
    if own is None:
        return set()
    dropped = []
    for track_id in sample.track_ids[:-1]:
        overlap = sample.overlaps.get(track_id)
        if overlap is None:
            continue
        if overlap_key(track_id, overlap[0], overlap[1]) in rejected:
            dropped.append(track_id)
    if not dropped:
        return set()

    kept = [
        tracks[str(t_id)]
        for t_id in sample.track_ids
        if t_id not in dropped and str(t_id) in tracks
    ]
    labels = set()
    text_labels = set()
    secondary = set()
    min_freq = own.min_freq
    max_freq = own.max_freq
    for t in kept:
        labels |= t.human_tags
        text_labels |= t.human_text_tags
        secondary |= t.secondary_tags
        if min_freq is not None:
            min_freq = None if t.min_freq is None else min(t.min_freq, min_freq)
        if max_freq is not None:
            max_freq = None if t.max_freq is None else max(t.max_freq, max_freq)
    lost = set(sample.tags) - labels
    sample.tags = sorted(labels)
    sample.text_tags = sorted(text_labels)
    non_bird = [tag for tag in sample.tags if tag not in ["noise", "bird"]]
    sample.first_tag = non_bird[0] if non_bird else sample.tags[0]
    sample.secondary_tags = sorted(secondary - labels)
    sample.min_freq = min_freq
    sample.max_freq = max_freq
    sample.track_ids = [t_id for t_id in sample.track_ids if t_id not in dropped]
    for t_id in dropped:
        sample.overlaps.pop(t_id, None)
    return lost


def mostly_removed(sample, removed):
    # more than half of the sample is in removed windows of its own track, the
    # sample's own track is last in track_ids
    windows = removed.get(str(sample.track_ids[-1]))
    if not windows:
        return False
    overlap = sum(
        max(0, min(sample.end, end) - max(sample.start, start))
        for start, end in windows
    )
    return overlap > (sample.end - sample.start) / 2


def filter_bird_windows(dataset, args):
    """Removes samples in birdnet windows (3s) of a track that birdnetcompare
    finds no bird and no clear signal in unless perch confidently agrees with
    the label, or that perch flags and birdnet finds neither the label nor a
    species of the same genus or family in. Windows failing only one check are
    kept and logged. With --best-segment a track's best segment is its only
    window. Samples mostly in removed windows of their track are removed.
    Perch rows from perchembed --full-track are matched to the windows they
    overlap, a track with one perch row uses it for all its windows"""
    import csv
    from argparse import Namespace
    from birdnetcompare import load_taxonomy, track_results

    perch = {}
    if args.perch_flags is not None:
        with open(args.perch_flags, newline="") as f:
            # track ids can clash between datasets so rows are matched on the
            # recording id as well, both prefixed for Train_001 and Train_002
            for row in csv.DictReader(f):
                # track ids are only unique within a recording, e.g. tier1
                # track ids are the clip number
                key = (str(row["recording_id"]), str(row["track_id"]))
                perch.setdefault(key, []).append(row)
        logging.info(
            "Loaded perch results for %s tracks from %s", len(perch), args.perch_flags
        )

    taxonomy = load_taxonomy(Path(__file__).parent / "eBird_taxonomy_v2024.csv")
    compare_args = Namespace(
        min_conf=args.birdnet_min_conf,
        tolerance=0.0,
        segment_length=3,
        clear_signal_db=args.clear_signal_db,
    )

    def window_perch(rows, start, end):
        if not rows or len(rows) == 1:
            return rows or []

        # the perch window covering most of the birdnet window decides it
        def overlap(p):
            return min(end, float(p["perch_end"])) - max(start, float(p["perch_start"]))

        best = max(rows, key=overlap)
        return [best] if overlap(best) > 0 else []

    def judge(r, tracks, outcomes, sections=None):
        """[(track id, start, end, remove)] of the birdnet windows of r's
        tracks, or with sections ({clip: {track id: [(start, end)]}}) of just
        those parts of the tracks"""
        windows = []
        # a merged recording (e.g. tier1 clips) has tracks from several clip
        # files, each with its own birdnet results, so check each clip
        for clip, clip_tracks in clip_tracks_of(r).items():
            if "birdnet" not in clip.metadata:
                continue
            compare_args.windows = None
            if sections is not None:
                if clip not in sections:
                    continue
                compare_args.windows = sections[clip]
            # a best segment track's only sample is its best segment, so that is
            # its only window
            compare_args.segments = {}
            if args.best_segment:
                compare_args.segments = {
                    str(t.id): (t.best_start, t.best_end)
                    for t in clip_tracks
                    if t.best_start is not None
                }
            # with --confirmed-tracks the recording's tracks are its confirmed
            # tracks, so judge those, their ids are the dataset's track ids
            clip_meta = clip.metadata
            if (
                getattr(args, "confirmed_tracks", False)
                and clip_meta.get(CONFIRMED_KEY) is not None
            ):
                clip_meta = dict(clip_meta, Tracks=clip_meta[CONFIRMED_KEY])
            # only the window rows are needed
            for _ in track_results(
                Path(clip.filename), clip_meta, taxonomy, compare_args, windows
            ):
                pass
        results = []
        for w in windows:
            track_id = str(w["track_id"])
            t = tracks.get(track_id)
            if t is None:
                continue
            label = ";".join(sorted(t.human_tags))
            if t.noise_track and not t.bird_track:
                # birdnet and perch only check bird labels
                outcomes.setdefault(label, Counter())["noise skipped"] += 1
                continue
            track_perch = perch.get((str(r.id), track_id))
            if not track_perch and t.confirmed:
                # perch is of the Tracks track(s) it was made from
                track_perch = [
                    row
                    for source in t.merged_tracks
                    for row in perch.get((str(r.id), str(source)), [])
                ]
            if perch and not track_perch:
                perch_missing.add((str(r.id), track_id))
            rows = window_perch(track_perch, w["window_start"], w["window_end"])
            outcome, remove = window_outcome(w, rows, args, t.human_tags)
            outcomes.setdefault(label, Counter())[outcome] += 1
            results.append((track_id, w["window_start"], w["window_end"], remove))
            if remove:
                logging.debug(
                    "Removing rec %s track %s %s window %s-%s, %s",
                    r.id,
                    track_id,
                    label,
                    w["window_start"],
                    w["window_end"],
                    outcome,
                )
        return results

    outcomes = {}
    overlap_outcomes = {}
    # bird tracks checked without perch results, e.g. a perch csv made before
    # the metadata ids changed
    perch_missing = set()
    removed_samples = 0
    dropped_labels = Counter()
    for r in dataset.recs.values():
        tracks = {str(t.id): t for t in r.tracks}
        removed = {}
        for track_id, start, end, remove in judge(r, tracks, outcomes):
            if remove:
                removed.setdefault(track_id, []).append((start, end))
        if removed and not args.filter_dry_run:
            keep = [s for s in r.samples if not mostly_removed(s, removed)]
            removed_samples += len(r.samples) - len(keep)
            r.samples = keep

        # a kept sample has the tags of tracks overlapping it, check each
        # overlap section with the same rules for the overlapping track, in
        # its own clip, and drop its tags where they reject it
        sections = {}
        for s in r.samples:
            for track_id, (start, end, _) in s.overlaps.items():
                t = tracks.get(str(track_id))
                if t is None:
                    continue
                clip = t.rec if t.rec is not None else r
                key = overlap_key(track_id, start, end)
                clip_sections = sections.setdefault(clip, {}).setdefault(key[0], [])
                if key[1:] not in clip_sections:
                    clip_sections.append(key[1:])
        if not sections:
            continue
        rejected = {
            overlap_key(track_id, start, end)
            for track_id, start, end, remove in judge(
                r, tracks, overlap_outcomes, sections
            )
            if remove
        }
        if rejected and not args.filter_dry_run:
            for s in r.samples:
                for tag in drop_removed_overlaps(s, rejected, tracks):
                    dropped_labels[tag] += 1

    dataset.samples = [s for r in dataset.recs.values() for s in r.samples]
    log_filter_outcomes(outcomes, "windows", args.filter_dry_run)
    logging.info("Removed %s samples in removed windows", removed_samples)
    log_filter_outcomes(overlap_outcomes, "overlap sections", args.filter_dry_run)
    if perch_missing:
        logging.warning(
            "%s bird tracks have no perch results in %s (matched by recording id"
            " and track id), e.g. %s",
            len(perch_missing),
            args.perch_flags,
            sorted(perch_missing)[:3],
        )
    if dropped_labels:
        logging.info(
            "Dropped labels of overlapping tracks from kept samples where their"
            " overlap section is rejected: %s",
            dict(dropped_labels.most_common()),
        )
    logging.info("Post filtering counts")
    dataset.print_sample_counts()


def trim_noise(dataset):
    dataset.samples = []
    # set tracks to start at first signal within the track start end and end with last signal
    for r in dataset.recs.values():
        # r.space_signals()
        tracks_del = []
        for t in r.tracks:
            offset = 0
            t_s = None
            t_e = 0
            for s in r.signals:
                if ((t.end - t.start) + (s[1] - s[0])) > max(t.end, s[1]) - min(
                    t.start, s[0]
                ):
                    if t_s is None:
                        t_s = max(t.start, s[0])

                    if t.end < s[1]:
                        t_e = t.end
                        break
                    else:
                        t_e = s[1]
                elif t_s is not None:
                    # Done
                    break
            if t_s is None:
                logging.warn("Rec %s track %s has no signal data", r.id, t.id)
                tracks_del.append(t)
            # r.tracks.remove()
            # print("track ", t.start, t.end, " now has", t_s, t_e, t.human_tags)
            t.start = t_s
            t.end = t_e
        for t in tracks_del:
            r.tracks.remove(t)
        r.recalc_tags()
        r.samples = []
        r.load_samples(dataset.config.segment_length, dataset.config.segment_stride)
        dataset.samples.extend(r.samples)


# Try add some more samples for underpresented labels
# Do this by not limiting long tracks to only 4 samples
# And by allowing samples that start at strides of 0.5 seconds instead of just
# one second
# If still very low will repeat samples
def undersample_ds(dataset):
    lbl_counts = dataset.get_counts()
    # if "bird" in lbl_counts:
    # del lbl_counts["bird"]
    # if "noise" in lbl_counts:
    # del lbl_counts["noise"]
    counts = list(lbl_counts.values())
    counts.sort(reverse=True)
    if len(counts) <= 1:
        return
    target_i = min(len(counts) - 1, 8)
    target_count = counts[target_i]
    target_count = target_count * 3 / 4
    # median = np.mean(counts)

    logging.info("COunts are %s", counts)
    extra_samples = {}
    high_samples = []
    # seeded from the global state so --seed reproduces it
    rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))

    for lbl, count in lbl_counts.items():
        extra_samples[lbl] = 0
        print(lbl, "Count ", count, target_count)
        if count > target_count:
            extra_samples[lbl] = count - target_count
            high_samples.append(lbl)
    logging.info(
        "Remove extra samples for %s target count %s",
        extra_samples,
        target_count,
    )
    # dataset.samples = []
    for lbl in high_samples:
        remove_chance = extra_samples[lbl] / lbl_counts[lbl]
        # print(f"Chance to remove {lbl} is {remove_chance}")
        recs = list(dataset.recs.values())
        random.shuffle(recs)
        total_bird = 0

        for rec in recs:
            samples_by_track = {}
            # should try remove samples from tracks with multiple samples
            rec_samples = []
            for sample in rec.samples:
                if lbl in sample.tags:
                    total_bird += 1
                    track_samples = samples_by_track.setdefault(sample.track_id, [])
                    track_samples.append(sample)
                    chance = rng.random()
                    # print("Checking against ",chance)
                    if chance < remove_chance:
                        # print(f"Remoing {lbl} sample")
                        dataset.remove(sample)
                    else:
                        rec_samples.append(sample)
                else:
                    rec_samples.append(sample)

            rec.samples = rec_samples
        print(f"Total {lbl} samples are {total_bird}")


# Try add some more samples for underpresented labels
# Do this by not limiting long tracks to only 4 samples
# And by allowing samples that start at strides of 0.5 seconds instead of just
# one second
# If still very low will repeat samples
def oversample_ds(original_ds, dataset, max_repeats=1):
    lbl_counts = dataset.get_counts()

    if "bird" in lbl_counts:
        del lbl_counts["bird"]
    if "noise" in lbl_counts:
        del lbl_counts["noise"]
    counts = list(lbl_counts.values())
    counts.sort(reverse=True)
    if len(counts) <= 1:
        return
    target_i = min(len(counts) - 1, 8)
    target_count = counts[target_i]
    # median = np.mean(counts)

    logging.info("COunts are %s", counts)
    extra_samples = {}
    low_samples = []
    for lbl, count in lbl_counts.items():
        extra_samples[lbl] = 0
        if count < target_count:
            extra_samples[lbl] = target_count - count
            low_samples.append(lbl)
    logging.info(
        "Try get extra samples for %s target count %s",
        extra_samples,
        target_count,
    )
    # dataset.samples = []
    for lbl in low_samples:
        unused_samples = {}
        small_stride_samples = {}
        used_samples = {}
        for clip_id, rec in original_ds.recs.items():
            if rec.id not in dataset.recs:
                continue
            for sample in rec.samples:
                if lbl in sample.tags:
                    used_samples[sample.id] = sample
            for unused in rec.unused_samples:
                if lbl in unused.tags:
                    unused_samples[unused.id] = unused
            for unused in rec.small_strides:
                if lbl in unused.tags:
                    small_stride_samples[unused.id] = unused
        # np.random.shuffle(extra_samples)
        logging.info(
            "Unused samples %s length %s missing %s",
            lbl,
            len(unused_samples),
            extra_samples[lbl],
        )
        selected_samples = np.random.choice(
            list(unused_samples.values()),
            int(min(len(unused_samples), extra_samples[lbl])),
            replace=False,
        )
        extra_samples[lbl] -= len(selected_samples)
        logging.info("Adding unused %s", len(selected_samples))

        for sample in selected_samples:
            sample.low_sample = True
            rec = original_ds.recs[sample.rec_id]
            rec.unused_samples.remove(sample)

            dataset.recs[sample.rec_id].samples.append(sample)
            dataset.samples.append(sample)

        # small stride smaples
        selected_samples = np.random.choice(
            list(small_stride_samples.values()),
            int(min(len(small_stride_samples), extra_samples[lbl])),
            replace=False,
        )
        extra_samples[lbl] -= len(selected_samples)
        logging.info("Adding small stride %s", len(selected_samples))
        for sample in selected_samples:
            sample.low_sample = True
            rec = original_ds.recs[sample.rec_id]
            rec.small_strides.remove(sample)

            dataset.recs[sample.rec_id].samples.append(sample)
            dataset.samples.append(sample)

        extra_samples[lbl] -= len(selected_samples)

        if extra_samples[lbl] > target_count / 2:
            repeat_samples = []
            repeat_small_strides = []
            repeat_unused_samples = []
            for rec in dataset.recs.values():
                if lbl not in rec.human_tags:
                    continue
                samples, small_strides, unused_samples = rec.get_samples(
                    dataset.config.segment_length,
                    dataset.config.segment_stride,
                    for_label=lbl,
                )
                repeat_samples.extend(samples)
                repeat_unused_samples.extend(unused_samples)
                repeat_small_strides.extend(small_strides)
                # logging.info(
                #     "Loaded extra sets for %s got %s and %s and %s",
                #     lbl,
                #     len(samples),
                #     len(small_strides),
                #     len(unused_samples),
                # )
            sample_index = 0

            sample_sets = [repeat_samples, repeat_small_strides, repeat_unused_samples]
            repeat = 0
            if len(repeat_samples) == 0:
                continue
            while extra_samples[lbl] >= 1 and (
                max_repeats is None or repeat / 3 < max_repeats
            ):
                logging.info("Running on %s repeat %s", lbl, repeat)
                sample_index = repeat % 3
                sample_set = sample_sets[sample_index]
                repeat += 1
                selected_samples = np.random.choice(
                    list(sample_set),
                    int(min(len(sample_set), extra_samples[lbl])),
                    replace=False,
                )
                extra_samples[lbl] -= len(selected_samples)
                logging.info(
                    "Adding %s for %s from sample index set %s missing %s",
                    len(selected_samples),
                    lbl,
                    sample_index,
                    extra_samples[lbl],
                )
                for sample in selected_samples:
                    sample.low_sample = True
                    dataset.recs[sample.rec_id].samples.append(sample)
                    dataset.samples.append(sample)


def remove_ignored_recs(dataset):
    """Remove the IGNORE_REC_IDS recordings (and their samples) from dataset"""
    ignored = [
        rec_id
        for rec_id, rec in dataset.recs.items()
        if rec.metadata.get("id") in IGNORE_REC_IDS
    ]
    for rec_id in ignored:
        dataset.remove_rec(rec_id)
    logging.info(
        "Removed %s clips of ignored recordings %s",
        len(ignored),
        sorted(IGNORE_REC_IDS),
    )


def main():
    init_logging()
    args = parse_args()
    if args.seed is None:
        # still pick and log a seed so any build can be reproduced
        args.seed = random.SystemRandom().randint(0, 2**31 - 1)
    logging.info("Using seed %s", args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    # print(args, args.__dict__)
    config = Config(**vars(args))
    # SEGMENT_LENGTH = args.seg_length
    # SEGMENT_STRIDE = args.stride
    # HOP_LENGTH = args.hop_length
    # BREAK_FREQ = args.break_freq
    # HTK = not args.slaney
    # FMIN = args.fmin
    # FMAX = args.fmax
    # N_MELS = args.mels
    if args.signal:
        dataset_from_signal(args)
        return
    # config = load_config(args.config_file)
    dataset = AudioDataset("all", config)
    dataset.load_meta(args.dir)
    remove_ignored_recs(dataset)
    if args.plot_signal:
        logging.info("Plotting signals")
        from otherdata import plot_signal

        plot_signal(dataset, Path(args.dir))
        return

    dataset.print_sample_counts()

    if args.filter_birds:
        filter_bird_windows(dataset, args)
    # off for now, only tier1 has secondary tags and there they are as much
    # the clip's labels as the primary ones, which aren't checked per sample.
    # The bird filter already compares birdnet with primary and secondary
    # tags. While off no samples get soft tags
    # check_secondary_tags(dataset, args)
    # for r in dataset.recs:
    #     if "whistler" not in r.human_tags:
    #         print(r.id, " missing", r.human_tags)
    # trim_noise(dataset)
    # return
    # dataset.load_meta()
    # return
    datasets = None
    if args.held_out_split:
        with open(args.held_out_split) as f:
            datasets = split_held_out(dataset, json.load(f))
    elif args.split_file:
        logging.info("Splitting by %s", args.split_file)
        with open(args.split_file, "r") as t:
            # add in some metadata stats
            meta = json.load(t)
        datasets = split_by_file(dataset, meta)
        rebin_split_bins(datasets, dataset)
        # else:
        logging.info("Remaining samples")
        dataset.print_sample_counts()

    if not args.held_out_split:
        logging.info("Splitting randomly")
        datasets = split_randomly(dataset, datasets=datasets, no_test=args.no_test)
    logging.info("Remaining samples")
    dataset.print_sample_counts()

    all_labels = set()
    for d in datasets:
        logging.info("")
        logging.info("%s Dataset", d.name)
        d.print_sample_counts()

        all_labels.update(d.labels)

    # for rec in dataset.recs.values():
    #     for s in rec.samples:
    #         logging.info("USed samples are %s", s)

    #     for unused in rec.unused_samples:
    #         logging.info("Not Used samples are %s", unused)
    if args.balance:
        logging.info("Balancing datasets")
        undersample_ds(datasets[0])
        undersample_ds(datasets[1])

        oversample_ds(dataset, datasets[0], max_repeats=5)
        oversample_ds(dataset, datasets[1])

        logging.info("After balance")
        for d in datasets[:2]:
            logging.info("")
            logging.info("%s Dataset", d.name)
            d.print_sample_counts()

            all_labels.update(d.labels)
    all_labels = list(all_labels)
    all_labels.sort()
    for d in datasets:
        d.labels = all_labels
        print("setting all labels", all_labels)
    validate_datasets(datasets)
    base_dir = args.out_dir
    if args.create_signal_wavs:
        record_dir = os.path.join(base_dir, "signal-data/")
        for dataset in datasets:
            dir = os.path.join(record_dir, dataset.name)

            print("Saving signal")
            create_signal_data(dataset, Path(dir), datasets[0].labels)
            # r_counts = dataset.get_rec_counts()
        return
    record_dir = os.path.join(base_dir, "training-data/")
    print("saving to", record_dir)
    # return
    dataset_counts = {}
    dataset_recs = {}
    # split_noise still needs the birdnet results
    if args.noise_dataset:
        use_track_birdnet([dataset] + datasets)
    free_metadata([dataset] + datasets, keep_birdnet=args.noise_dataset)
    # every primary, secondary and soft tag, so training can look up tags that
    # are only ever secondary or soft
    all_tags = set(datasets[0].labels)
    for dataset in datasets:
        dir = os.path.join(record_dir, dataset.name)
        # before split_noise, which removes recordings that only have noise, so
        # the split file can rebuild them
        dataset_recs[dataset.name] = list(dataset.recs.keys())
        noise_ds = None
        if args.noise_dataset:
            # noise only samples go to the noise dataset, not the main one
            dataset, noise_ds = split_noise(dataset, args)
        dataset_counts[dataset.name] = {}
        # rec_counts and sample_counts are primary labels, which label
        # selection uses
        for prefix, tags in (
            ("", "tags"),
            ("secondary_", "secondary_tags"),
            ("soft_", "soft_tags"),
        ):
            r_counts = {k: len(v) for k, v in dataset.get_rec_counts(tags=tags).items()}
            dataset_counts[dataset.name][f"{prefix}rec_counts"] = r_counts
            dataset_counts[dataset.name][f"{prefix}sample_counts"] = dataset.get_counts(
                tags=tags
            )
            for sample in dataset.samples:
                all_tags.update(getattr(sample, tags))
        create_tf_records(dataset, dir, datasets[0].labels, num_shards=100)
        if noise_ds is not None:
            logging.info("%s noise dataset", dataset.name)
            noise_ds.print_sample_counts()
            create_tf_records(
                noise_ds,
                os.path.join(record_dir, "noise", dataset.name),
                datasets[0].labels,
                num_shards=100,
            )

        # dataset.saveto_numpy(os.path.join(base_dir))
    # dont need dataset anymore just need some meta
    meta_filename = f"{base_dir}/training-data/training-meta.json"
    meta_data = {
        # "segment_length": SEGMENT_LENGTH,
        # "segment_stride": SEGMENT_STRIDE,
        # "hop_length": HOP_LENGTH,
        # "n_mels": N_MELS,
        # "fmin": FMIN,
        # "fmax": FMAX,
        # "break_freq": BREAK_FREQ,
        # "htk": HTK,
        "labels": sorted(all_tags),
        "primary_labels": datasets[0].labels,
        "type": "audio",
        "counts": dataset_counts,
        "by_label": False,
        "relabbled": RELABEL,
    }
    meta_data.update(config.__dict__)
    with open(meta_filename, "w") as f:
        json.dump(meta_data, f, indent=4)

    # recording ids in each dataset, kept under "recs" so this file can be
    # passed straight to --split-file to rebuild the same split
    split_filename = f"{base_dir}/training-data/training-split.json"
    with open(split_filename, "w") as f:
        json.dump({"seed": config.seed, "recs": dataset_recs}, f, indent=4)


def use_track_birdnet(datasets):
    """Gives recordings without their own birdnet results (birdnetanalyse.py)
    those of their tracks (addtracks.py), for split_noise. Both are in the
    recording's times. Call before free_metadata, which removes the tracks"""
    used = set()
    without = set()
    for dataset in datasets:
        for rec in dataset.recs.values():
            if rec.id in used or "birdnet" in rec.metadata:
                continue
            tracks = rec.metadata.get("Tracks") or rec.metadata.get("tracks") or []
            results = [t["birdnet"] for t in tracks if t.get("birdnet") is not None]
            if results:
                rec.metadata["birdnet"] = [d for r in results for d in r]
                used.add(rec.id)
            else:
                without.add(rec.id)
    logging.info(
        "Noise check using the tracks' birdnet results for %s recordings, %s have "
        "no birdnet results so aren't checked",
        len(used),
        len(without),
    )


def free_metadata(datasets, keep_birdnet=False):
    """Removes the lists and dicts (tracks, signals, birdnet...) from the
    metadata of every recording, and of the clips merged into them, once the
    samples are made and split. Writing the records only uses the Track and
    AudioSample objects. Keeps the plain values and location, which
    Recording.clone reads, and birdnet if split_noise still needs it"""
    keep = {"location"}
    if keep_birdnet:
        keep.add("birdnet")
    for dataset in datasets:
        for rec in dataset.recs.values():
            for r in [rec] + [t.rec for t in rec.tracks if t.rec is not None]:
                r.signals = []
                r.noises = []
                for k in [
                    k
                    for k, v in r.metadata.items()
                    if isinstance(v, (list, dict)) and k not in keep
                ]:
                    del r.metadata[k]


def birdnet_bird(rec, sample, min_conf, taxonomy):
    # a birdnet bird detection overlapping the sample
    from birdnetcompare import detection_taxon

    return any(
        d["confidence"] >= min_conf
        and d["start"] < sample.end
        and d["end"] > sample.start
        and detection_taxon(d, taxonomy) is not None
        for d in rec.metadata.get("birdnet", [])
    )


def split_noise(dataset, args):
    # move samples whose labels are all noise labels into their own dataset,
    # kept per split so noise mixed into training never comes from validation
    # or test recordings. Noise samples birdnet hears a bird in aren't only
    # noise so are dropped. Recordings left with no samples are removed
    from birdsconfig import NOISE_LABELS
    from birdnetcompare import load_taxonomy

    taxonomy = load_taxonomy(Path(__file__).parent / "eBird_taxonomy_v2024.csv")
    noise_ds = AudioDataset(dataset.name, dataset.config)
    with_bird = 0
    for rec in list(dataset.recs.values()):
        noise_samples = [
            s for s in rec.samples if all(tag in NOISE_LABELS for tag in s.tags)
        ]
        for sample in noise_samples:
            if birdnet_bird(rec, sample, args.noise_birdnet_conf, taxonomy):
                with_bird += 1
            else:
                noise_ds.add_sample(rec, sample)
            rec.samples.remove(sample)
            dataset.remove(sample)
        if len(rec.samples) == 0:
            del dataset.recs[rec.id]
    logging.info(
        "%s moved %s noise only samples to noise dataset, dropped %s birdnet "
        "heard a bird in (conf >= %s)",
        dataset.name,
        len(noise_ds.samples),
        with_bird,
        args.noise_birdnet_conf,
    )
    return dataset, noise_ds


def validate_datasets(datasets):
    """A recording (and every sample and bin of it) must be in only one of
    train, validation, test"""
    for key in ("bin_id", "rec_id"):
        ids = [(d.name, {str(getattr(s, key)) for s in d.samples}) for d in datasets]
        # recordings added whole (split_by_file) are in recs
        if key == "rec_id":
            ids = [
                (n, i | {str(r) for r in d.recs}) for (n, i), d in zip(ids, datasets)
            ]
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                shared = ids[a][1] & ids[b][1]
                if shared:
                    raise ValueError(
                        f"{len(shared)} {key}s in both {ids[a][0]} and {ids[b][0]}, "
                        f"e.g. {sorted(shared)[:10]}"
                    )


def create_signal_data(dataset, output_path, labels):
    if output_path.is_dir():
        logging.info("Clearing dir %s", output_path)
        for child in output_path.glob("*"):
            if child.is_file():
                child.unlink()
    output_path.mkdir(parents=True, exist_ok=True)
    recs = dataset.recs.values()
    np.random.shuffle(recs)
    audio_data = {}
    print("recs are", len(recs))
    sr = 48000
    for r in recs:
        r.space_signals()
        loaded = r.load_recording(resample=sr)
        if not loaded:
            continue
        for t in r.tracks:
            track_data = []
            # print("Checking", t, r.signals)
            for s in r.signals:
                if ((t.end - t.start) + (s[1] - s[0])) > max(t.end, s[1]) - min(
                    t.start, s[0]
                ):
                    # print("signal at ", t.start, t.end, s)
                    pre_sig = s[0] - t.start
                    t_e = min(s[1], t.end) * sr
                    t_s = max(s[0], t.start) * sr
                    t_e = math.ceil(t_e)
                    t_s = math.floor(t_s)
                    # print("getting data from", len(r.rec_data), t_s, t_e)
                    track_data.extend(r.rec_data[t_s:t_e])
                elif s[0] > t.start:
                    break
            key = t.tags_key
            if key in audio_data:
                offset = len(audio_data[key][1])
                audio_data[key][1].extend(track_data)
                meta = audio_data[key][2]["recs"]
                rec_meta = meta.setdefault(r.id, {})
                rec_meta[t.id] = [offset, offset + len(track_data)]
            else:
                audio_data[key] = (
                    1,
                    track_data,
                    {
                        "recs": {r.id: {t.id: [0, len(track_data)]}},
                    },
                )
        r.rec_data = None
        # print("adding data", len(track_data), key)
        save_data(audio_data, output_path, min_seconds=10)
    save_data(audio_data, output_path, min_seconds=None)


def save_data(audio_data, output_dir, sr=48000, min_seconds=10):
    for l in audio_data.keys():
        data = audio_data[l]
        if len(data) == 0:
            continue
        if min_seconds is None or len(data[1]) > sr * min_seconds:
            name = output_dir / f"{l}-{data[0]}.wav"
            sf.write(str(name), data[1], sr)
            name = output_dir / f"{l}-{data[0]}.txt"

            with open(name, "w") as f:
                json.dump(data[2], f, indent=4)
            print("Saving", name)
            # data[0] += 1
            # data[1] = []
            # data[2] = {"recs": {}}
            audio_data[l] = (data[0] + 1, [], {"recs": {}})


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dir", help="Dir to load")
    parser.add_argument("--no-test", action="count", help="NO test set")
    parser.add_argument("--signal", action="count", help="Load signal data")
    parser.add_argument(
        "--create-signal-wavs", action="count", help="Create signal wavs"
    )

    parser.add_argument("-c", "--config-file", help="Path to config file to use")
    parser.add_argument("-m", "--mels", default=160, help="Number of mels to use")
    parser.add_argument("-b", "--break-freq", default=1000, help="Break freq to use")
    parser.add_argument(
        "--slaney", action="count", help="Use slaney or htk (htk for custom break freq)"
    )
    parser.add_argument("--hop-length", default=281, help="Number of hops to use")
    parser.add_argument("--fmin", default=100, help="Min freq")
    parser.add_argument("--fmax", default=11000, help="Max Freq")
    parser.add_argument(
        "--seg-length", default=3, type=int, help="Segment length in seconds"
    )
    parser.add_argument("--stride", default=1, type=float, help="Segment stride")
    parser.add_argument(
        "out_dir", default="/data/audio-data", help="Directory to place files in"
    )
    parser.add_argument(
        "--filter-freq",
        default=True,
        action="count",
        help="Filter frequency of tracks",
    )
    parser.add_argument(
        "--dont-tighten-tracks",
        default=False,
        action="store_true",
        help="Dont Tighten tracks to the best 3 seconds",
    )
    parser.add_argument(
        "--best-segment",
        default=False,
        action="store_true",
        help="Only use each tracks best segment as its sample",
    )
    parser.add_argument(
        "--confirmed-tracks",
        default=False,
        action="store_true",
        help="Use a recording's confirmed-tracks (write_best_windows.py) in "
        "place of its Tracks when it has them, recordings without them use "
        "Tracks as before",
    )
    parser.add_argument(
        "--presence-overlap",
        type=float,
        default=1.5,
        help="With --confirmed-tracks, seconds a probe window where a bird of "
        "a track scored (its primary_starts / secondary_starts) must overlap a "
        "sample to add that bird's label, e.g. from an overlapping clip",
    )
    parser.add_argument(
        "--dont-filter-rms",
        default=False,
        action="store_true",
        help="Filter tracks which the rms isnt high enogh",
    )

    parser.add_argument(
        "--balance",
        default=False,
        action="count",
        help="Try balance labels by oversampling low sample classess (doesn't seem to be effective)",
    )
    parser.add_argument(
        "--plot-signal",
        default=False,
        action="count",
        help="Plot signal percent",
    )

    parser.add_argument(
        "--no-filter",
        dest="filter_birds",
        action="store_false",
        help="Don't remove tracks with no birdnet bird or clear signal that perch "
        "also flags",
    )
    parser.add_argument(
        "--filter-dry-run",
        action="store_true",
        help="Only log what the bird filter would remove",
    )
    parser.add_argument(
        "--perch-flags",
        default=None,
        help="perch-flags.csv from perchembed.py --analyse",
    )
    parser.add_argument(
        "--secondary-min-overlap",
        type=float,
        default=1.5,
        help="Seconds a birdnet detection of a secondary tag must overlap a "
        "sample by for it to stay a secondary tag rather than a soft tag",
    )
    parser.add_argument(
        "--filter-non-bird",
        nargs="*",
        default=["frog", "weta"],
        help="Non bird labels birdnet can't check that the bird filter also "
        "checks, using signal and perch. Pass with no labels to turn off",
    )
    parser.add_argument(
        "--perch-remove-doubt",
        type=float,
        default=0.9,
        help="Remove perch flagged tracks birdnet disagrees with if perch doubt is at least this",
    )
    parser.add_argument(
        "--perch-remove-other-prob",
        type=float,
        default=0.7,
        help="With --perch-remove-doubt, the perch probe must also predict a label the track isn't tagged with with at least this probability",
    )
    parser.add_argument(
        "--perch-agree-prob",
        type=float,
        default=0.5,
        help="Perch agrees with a track's labels if the probe predicts one of them, or one of them is its knn neighbours' most common tag for at least this fraction of them",
    )
    parser.add_argument(
        "--birdnet-min-conf",
        type=float,
        default=0.1,
        help="Ignore birdnet detections below this confidence",
    )
    parser.add_argument(
        "--clear-signal-db",
        type=float,
        default=12,
        help="Minimum signal strength (db above background) for a clear signal",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for random generation, saved in training-meta.json. A random "
        "seed is picked and logged if not given",
    )
    parser.add_argument(
        "--no-noise-dataset",
        dest="noise_dataset",
        action="store_false",
        help="Keep samples whose labels are all in NOISE_LABELS in the main "
        "dataset, by default they are written to training-data/noise/<split> "
        "for mixing in as background noise",
    )
    parser.add_argument(
        "--noise-birdnet-conf",
        type=float,
        default=0.5,
        help="Noise only samples overlapping a birdnet bird "
        "detection with at least this confidence are dropped. Uses the "
        "recording's birdnet results (birdnetanalyse.py), else its tracks' "
        "(addtracks.py)",
    )
    parser.add_argument(
        "--tag-from",
        action="append",
        choices=["birdnet", "cacophony", "both"],
        help="Only use automatic tags (auto_tagger.py) found by this, repeat "
        "for more e.g. --tag-from both --tag-from birdnet. both for tags "
        "BirdNET and the cacophony model agree on. BirdNET tags "
        "for labels the model doesn't have are kept with both, animals (sheep, "
        "goat) whichever model found them. Secondary and "
        "human tags are always used. Default all",
    )
    parser.add_argument(
        "--tag-from-labels",
        type=lambda v: [l for l in v.split(",") if l],
        help="Comma separated labels e.g. sonthr1,yellow2 that --tag-from "
        "applies to, other labels' automatic tags are all used. Default all labels",
    )
    parser.add_argument(
        "--auto-tags",
        choices=["ignore", "include", "only"],
        default="ignore",
        help="Tags from scripts/auto_tagger.py: ignore them (default, e.g. the "
        "main build), include them (xeno-canto) or only make samples from "
        "tracks with them, other tracks' labels still go on samples they "
        "overlap (our own recordings auto tagged)",
    )
    parser.add_argument(
        "--skip-track-sources",
        type=lambda v: [s for s in v.split(",") if s],
        help='Comma separated track "source"s to leave out, e.g. tier1 for the '
        "tier1 tracks scripts/auto_tagger.py --hinted made window tracks of",
    )
    parser.add_argument(
        "--held-out-split",
        help="An earlier build's training-split.json: every recording goes to "
        "train except those it has in validation or test, or sharing their "
        "split key, which are left out. In place of a random split",
    )
    parser.add_argument(
        "--split-file",
        default=None,
        help="Split the dataset using clip ids specified in this file",
    )
    args = parser.parse_args()
    if args.best_segment and args.dont_tighten_tracks:
        # best_start and best_end are only set when tightening tracks
        parser.error("--best-segment needs tracks to be tightened")
    args.dir = Path(args.dir)
    return args


def init_logging():
    """Set up logging for use by various classifier pipeline scripts.

    Logs will go to stderr.
    """

    fmt = "%(asctime)s %(process)d %(thread)s:%(levelname)7s %(message)s"
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format=fmt, datefmt="%Y-%m-%d %H:%M:%S"
    )


if __name__ == "__main__":
    main()
