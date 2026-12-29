import re
import sys
import math
import argparse
import matplotlib.pyplot as plt

import tensorflow as tf
from functools import partial
import numpy as np
import time
import json
import logging
import librosa
import librosa.display
from custommel import mel_f
from pathlib import Path
from birdsconfig import TagFrom
from birdsconfig import (
    ANIMAL_LABELS,
    ALL_BIRDS,
    RELABEL_MAP,
    BIRD_TRAIN_LABELS,
    EXTRA_LABELS,
    EXCLUDED_LABELS,
    OTHER_LABELS,
    HUMAN_LABELS,
    NOISE_LABELS,
    UNTRAINED_GROUPS,
)

BIRD_PATH = []
NOISE_PATH = []
NZ_BOX = [166.509144322, -34.4506617165, 178.517093541, -46.641235447]

AUTOTUNE = tf.data.AUTOTUNE


insect = None
fp = None
HOP_LENGTH = 273
N_MELS = 160
SR = 48000
BREAK_FREQ = 1000
NFFT = 4096

FMIN = 100
FMAX = 11000
MEL_WEIGHTS = mel_f(48000, N_MELS, FMIN, FMAX, NFFT, BREAK_FREQ)
MEL_WEIGHTS = tf.constant(MEL_WEIGHTS)
MOREPORK_MAX = 1200
# remap value for noise tags when noise isn't a label, gives an empty label
# like an excluded tag (-1) but the sample is kept as a negative
NOISE_TAG = -2
# remap value for species that aren't trained on, an empty label kept as a
# negative so the model learns not to predict trained labels for other birds.
# A noise label is removed as a bird is in the sample
UNTRAINED_TAG = -3
# labels need this many validation recordings for their validation results to
# be trusted, labels with fewer are still trained on
MIN_VAL_RECS = 10
# filled by set_specific_by_count
EVALUATED_LABELS = []


def set_merge_labels(new_merge):
    global RELABEL_MAP
    RELABEL_MAP = new_merge
    logging.info("Set merge %s", new_merge)


COUNT_SPLITS = ["train", "validation", "test"]
COUNT_KEYS = ["sample_counts", "rec_counts"]


def combine_counts(metas):
    """A meta with the counts of all the metas summed per split and label, for
    set_specific_by_count to choose labels from all the datasets together.

    Counts of a split are {"sample_counts": {label: n}, "rec_counts": ...}, or
    in older datasets (e.g. the animal ones) just {label: n}, which are taken
    as sample counts as those have no recording counts
    """
    combined = {s: {k: {} for k in COUNT_KEYS} for s in COUNT_SPLITS}
    labels = set()
    for meta in metas:
        labels.update(meta.get("labels", []))
        for split, split_counts in (meta.get("counts") or {}).items():
            if split not in combined or not split_counts:
                continue
            if any(k in split_counts for k in COUNT_KEYS):
                by_key = {k: split_counts.get(k) or {} for k in COUNT_KEYS}
            else:
                by_key = {"sample_counts": split_counts}
            for key, label_counts in by_key.items():
                total = combined[split][key]
                for label, n in label_counts.items():
                    if isinstance(n, (int, float)):
                        total[label] = total.get(label, 0) + n
    return {"counts": combined, "labels": sorted(labels)}


def set_specific_by_count(meta):
    counts = meta["counts"]
    training = counts["train"]["sample_counts"]
    training_rec = counts["train"]["rec_counts"]

    validation = counts["validation"]["sample_counts"]
    validation_rec = counts["validation"]["rec_counts"]
    if "ebird_ids" in meta:
        ebird_ids = meta["ebird_ids"]
    else:
        ebird_ids = meta["labels"]
    # just for until dataset is build with ebird ids
    # ebird_id_to_labels = {}
    # for label, ebird_id in zip(meta["labels"], ebird_ids):
    #     if ebird_id in ebird_id_to_labels:
    #         ebird_id_to_labels[ebird_id].append(label)
    #     else:
    #         ebird_id_to_labels[ebird_id] = [label]
    # #        logging.info("Adding %s for %s",ebird_id,label)

    dataset_lbls = ["train samples", "rec counts", "validation sample", "val recs"]
    count_dics = [training, training_rec, validation, validation_rec]
    # for v, lbl_list in ebird_id_to_labels.items():
    #     for k in lbl_list:
    #         for dataset_lbl, dataset in zip(dataset_lbls, count_dics):
    #             if k in dataset:
    #                 if v not in dataset:
    #                     dataset[v] = 0
    #                 total_count = dataset[k]
    #                 if v in dataset:
    #                     total_count += dataset[v]
    #                 dataset[k] = total_count
    #                 logging.info(
    #                     "%s - Adding samples of %s to  %s for a total of %s",
    #                     dataset_lbl,
    #                     k,
    #                     v,
    #                     total_count,
    #                 )

    #                 if v in dataset:
    #                     dataset[v] = total_count
    #                 logging.info(
    #                     "%s Setting total of %s to %s", dataset_lbl, v, total_count
    #                 )

    # set counts to be counts of all merged labels
    for k, v in RELABEL_MAP.items():
        for dataset_lbl, dataset in zip(dataset_lbls, count_dics):
            if k in dataset:
                if v not in dataset:
                    dataset[v] = 0
                total_count = dataset[k]
                if v in dataset:
                    total_count += dataset[v]
                dataset[k] = total_count
                logging.info(
                    "%s - Adding samples of %s to  %s for a total of %s",
                    dataset_lbl,
                    k,
                    v,
                    total_count,
                )

                if v in dataset:
                    dataset[v] = total_count
                    logging.info(
                        "%s Setting total of %s to %s", dataset_lbl, v, total_count
                    )

    labels_with_data = []
    for label, count in training.items():
        rec_count = training_rec.get(label, 0)
        if label not in validation:
            continue
        val_count = validation[label]
        val_recs = validation_rec.get(label, 0)
        if count > 50 and rec_count > 50 and val_recs >= MIN_VAL_RECS:
            labels_with_data.append(label)
            if label not in ALL_BIRDS and label not in RELABEL_MAP:
                logging.info("Have data for %s but not included ", label)
            if label in ALL_BIRDS and label not in BIRD_TRAIN_LABELS:
                BIRD_TRAIN_LABELS.append(label)
                logging.info(
                    "Using %s because have data samples: %s and recs %s val samples %s val recs %s:",
                    label,
                    count,
                    rec_count,
                    val_count,
                    val_recs,
                )

    for label, val_recs in validation_rec.items():
        if val_recs >= MIN_VAL_RECS:
            if label not in EVALUATED_LABELS:
                EVALUATED_LABELS.append(label)
        else:
            logging.info(
                "%s has %s validation recordings, needs %s to be evaluated",
                label,
                val_recs,
                MIN_VAL_RECS,
            )


def get_excluded_labels(labels):
    excluded_labels = []
    for l in labels:
        if l in EXCLUDED_LABELS:
            excluded_labels.append(l)
        elif l in NOISE_LABELS and "noise" in labels:
            continue
        elif l in HUMAN_LABELS and "human" in labels:
            continue
        elif l in OTHER_LABELS and "other" in labels:
            continue
        elif l not in BIRD_TRAIN_LABELS and l not in EXTRA_LABELS:
            excluded_labels.append(l)
    # keep labels that merge into a used label, v may not be in labels so
    # would never be excluded e.g. kelgul -> gull
    # set_specific_by_count gives the merged count to the last label merged in
    # so a merged label is used if any label merging into it is used
    kept_merged = {
        v for k, v in RELABEL_MAP.items() if k in labels and k not in excluded_labels
    }
    for k, v in RELABEL_MAP.items():
        if k not in excluded_labels or k in EXCLUDED_LABELS:
            continue
        kept = (
            v in kept_merged
            or v in BIRD_TRAIN_LABELS
            or v in EXTRA_LABELS
            or (v in labels and v not in excluded_labels)
        )
        if kept:
            excluded_labels.remove(k)
    return excluded_labels


DIMENSIONS = (160, 188)

mel_s = (N_MELS, 513)
sftf_s = (2049, 188)
mfcc_s = (20, 188)
# [mels, time, channels] so image width is time
DIMENSIONS = (mel_s[0], mel_s[1], 1)
YAMNET_EMBEDDING_SHAPE = (6, 1024)
EMBEDDING_SHAPE = (1280,)


import random

# labels to apply weighting to if  y true is generic "bird"
NZ_BIRD_LOSS_WEIGHTING = []
BIRD_WEIGHTING = []
SPECIFIC_BIRD_MASK = []


# tier1 rec ids can be prefixed with their folder e.g. Train_001-AA138_BIRA_..
TIER1_PREFIX = "^Train_[0-9]+-"
DROP_TABLES = {}


def drop_tracks_table(path):
    """Lookup table of the "rec_id,track_id" lines in path, records with any
    of these tracks are dropped. Loaded once per file"""
    path = str(path)
    if path not in DROP_TABLES:
        keys = set()
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                rec_id, track_id = line.rsplit(",", 1)
                rec_id = re.sub(TIER1_PREFIX, "", rec_id.strip())
                keys.add(f"{rec_id}|{track_id.strip()}")
        logging.info("Dropping records with any of %s tracks in %s", len(keys), path)
        keys = sorted(keys)
        DROP_TABLES[path] = tf.lookup.StaticHashTable(
            tf.lookup.KeyValueTensorInitializer(
                tf.constant(keys), tf.ones(len(keys), dtype=tf.int32)
            ),
            default_value=0,
        )
    return DROP_TABLES[path]


def keep_track(rec_id, track_ids, table):
    """False if any of the record's tracks (space separated track_ids, its own
    track last and any overlapping tracks whose labels it has) is in table"""
    rec_id = tf.strings.regex_replace(rec_id, TIER1_PREFIX, "")
    keys = rec_id + "|" + tf.strings.split(track_ids, " ")
    return tf.reduce_all(table.lookup(keys) == 0)


def filter_label_sources(dataset, sources):
    """Keeps the serialized records whose every label (audio/tag_from, a
    birdsconfig.TagFrom per label) is a person's or from one of sources, e.g.
    ["birdnet", "both"]. Records without audio/tag_from (built before it, or
    with only human tags) are kept"""
    keep = [int(TagFrom.HUMAN)] + [int(TagFrom[s.upper()]) for s in sources]
    keep = tf.constant(sorted(set(keep)), tf.int64)

    def keep_record(raw):
        tag_from = tf.io.parse_single_example(
            raw, {"audio/tag_from": tf.io.VarLenFeature(tf.int64)}
        )["audio/tag_from"].values
        allowed = tf.reduce_any(tf.equal(tag_from[:, None], keep[None, :]), axis=1)
        return tf.reduce_all(allowed)

    return dataset.filter(keep_record)


def load_dataset(filenames, num_labels, labels, args):
    deterministic = args.get("deterministic", False)
    if not deterministic:
        logging.info("Shuffling filenames")
        random.shuffle(filenames)
    read_record = args.get("read_record", read_tfrecord)
    #
    #     image_size,
    #     labeled=True,
    #     augment=False,
    #     preprocess_fn=None,
    #     include_features=False,
    #     only_features=False,
    #     one_hot=True,
    # ):
    ignore_order = tf.data.Options()
    ignore_order.experimental_deterministic = (
        deterministic  # disable order, increase speed
    )
    dataset = tf.data.TFRecordDataset(
        filenames, num_parallel_reads=AUTOTUNE, compression_type="GZIP"
    )

    # dataset = dataset.interleave(tf.data.TFRecordDataset, cycle_length=4)
    # automatically interleaves reads from multiple files
    dataset = dataset.with_options(
        ignore_order
    )  # uses data as soon as it streams in, rather than in its original order

    one_hot = args.get("one_hot", True)
    dataset = dataset.apply(tf.data.experimental.ignore_errors())
    label_sources = args.get("label_sources")
    if label_sources:
        logging.info("Only samples whose labels are from %s or people", label_sources)
        dataset = filter_label_sources(dataset, label_sources)
    # dataset = dataset.filter(filter_short)

    # set up weighting based on specific and generic birds
    global NZ_BIRD_LOSS_WEIGHTING, BIRD_WEIGHTING, SPECIFIC_BIRD_MASK, GENERIC_BIRD_MASK
    SPECIFIC_BIRD_MASK = np.zeros(num_labels)
    BIRD_WEIGHTING = np.zeros(num_labels)
    NZ_BIRD_LOSS_WEIGHTING = np.zeros(num_labels)
    GENERIC_BIRD_MASK = np.zeros(num_labels)
    if "rifleman" in labels:
        NZ_BIRD_LOSS_WEIGHTING[labels.index("rifleman")] = 1
    if "bird" in labels:
        NZ_BIRD_LOSS_WEIGHTING[labels.index("bird")] = 1
        BIRD_WEIGHTING[labels.index("bird")] = 1
        GENERIC_BIRD_MASK[labels.index("bird")] = 1

    for i, l in enumerate(labels):
        if (l in ALL_BIRDS or l in BIRD_TRAIN_LABELS) and l != "bird":
            SPECIFIC_BIRD_MASK[i] = 1
    SPECIFIC_BIRD_MASK = tf.constant(SPECIFIC_BIRD_MASK, dtype=tf.float32)
    BIRD_WEIGHTING = tf.constant(BIRD_WEIGHTING, dtype=tf.float32)
    NZ_BIRD_LOSS_WEIGHTING = tf.constant(NZ_BIRD_LOSS_WEIGHTING, dtype=tf.float32)
    GENERIC_BIRD_MASK = tf.constant(GENERIC_BIRD_MASK, dtype=tf.float32)

    dataset = dataset.map(
        partial(
            read_record,
            num_labels=num_labels,
            one_hot=one_hot,
            filter_freq=args.get("filter_freq", False),
            random_butter=args.get("random_butter", 0),
            only_features=args.get("only_features", False),
            features=args.get("features", False),
            multi=args.get("multi_label", True),
            load_raw=args.get("load_raw", True),
            remap_table=args.get("remap_table"),
            extra_table=args.get("extra_table"),
            noise_index=args.get("noise_index"),
            exclusive_noise=args.get("add_noise_label", False),
        ),
        num_parallel_calls=AUTOTUNE,
        deterministic=deterministic,
    )

    drop_tracks = args.get("drop_tracks")
    if drop_tracks and read_record is read_tfrecord:
        table = drop_tracks_table(drop_tracks)
        dataset = dataset.filter(lambda x, y: keep_track(y[3], y[4], table))

    # if args.get("filter_bad", False):
    #     logging.info("Filtering bad")
    #     dataset = dataset.filter(lambda x, y: not filter_bad_tracks(x, y, labels))
    if args.get("only_features", False):
        logging.info("Removing Nan")

        filter_nan = lambda x, y: filter_nan_samples(x)
    else:
        if args.get("features"):
            logging.info("Removing feature Nan")

            filter_nan = (
                lambda x, y: not tf.reduce_any(tf.math.is_nan(x[0]))
                and tf.math.count_nonzero(x[1]) > 0
                and tf.math.count_nonzero(x[2]) > 0
            )
        else:
            logging.info("Removing Nan")

            filter_nan = lambda x, y: filter_nan_samples(x)

            # filter_nan = lambda x, y: not tf.reduce_any(tf.math.is_nan(x))
    dataset = dataset.filter(filter_nan)
    if args.get("one_hot", True):
        # excluded samples have a negative label, noise only samples are all zeros
        filter_excluded = lambda x, y: tf.math.reduce_sum(y[0]) >= 0
    else:
        filter_excluded = lambda x, y: tf.math.greater(y[0], -1)

    dataset = dataset.filter(filter_excluded)

    # mel conversion is done after filtering so it only runs on kept samples
    if not args.get("load_raw", True) and not args.get("only_features", False):
        logging.info("Mapping mel")
        dataset = dataset.map(
            partial(
                mel_map,
                features=args.get("features", False),
                pcen=args.get("pcen", False),
            ),
            num_parallel_calls=AUTOTUNE,
            deterministic=deterministic,
        )
    return dataset


def mel_map(x, y, features=False, pcen=False):
    if features:
        x = (spectrogram_to_mel(x[0], pcen), *x[1:])
    else:
        x = spectrogram_to_mel(x, pcen)
    return x, y


@tf.function
def filter_nan_samples(features):
    is_nan_mask = tf.math.is_nan(features)
    inf_mask = tf.math.is_inf(features)
    has_nan = tf.math.reduce_any(tf.math.logical_or(is_nan_mask, inf_mask))
    return tf.math.logical_not(has_nan)


def cap_labels(dataset, labels, dist, combos, epoch_size, cap):
    """Subsamples labels with more than cap training samples, afresh each
    epoch (the filter is after the cache and shuffle) so every sample is still
    used over the run. A sample is kept with the best chance of its labels,
    min(1, cap / count), so one with a rarer label is always kept, and
    samples with no label (noise only, untrained birds) and noise aren't
    capped. Returns the dataset and the expected epoch size"""
    keep = np.ones(len(labels), dtype=np.float32)
    for i, label in enumerate(labels):
        if label != "noise" and dist[i] > cap:
            keep[i] = cap / dist[i]
            logging.info(
                "Capping %s at %s of %s samples, keeping %.1f%% each epoch",
                label,
                cap,
                int(dist[i]),
                100 * keep[i],
            )

    def keep_chance(key):
        return max((keep[i] for i in key), default=1.0)

    if combos:
        expected = int(sum(count * keep_chance(key) for key, count in combos.items()))
    else:
        # no combinations, roughly as if each sample had one label
        expected = int(epoch_size * float(np.sum(dist * keep) / max(np.sum(dist), 1)))
    logging.info(
        "Label cap %s, about %s of %s samples each epoch", cap, expected, epoch_size
    )
    keep_t = tf.constant(keep)

    def keep_sample(x, y):
        label = y[0] if isinstance(y, (tuple, list)) else y
        positive = tf.cast(label, tf.float32) > 0
        chance = tf.reduce_max(tf.where(positive, keep_t, 0.0))
        chance = tf.where(tf.reduce_any(positive), chance, 1.0)
        return tf.random.uniform([]) < chance

    return dataset.filter(keep_sample), expected


def get_distribution(dataset, num_labels, batched=True, one_hot=True, combos=None):
    """combos, if a dict is given, is filled with counts of each unique label
    combination keyed by a tuple of label indexes (one hot labels only)"""
    dist = np.zeros((num_labels), dtype=np.float32)
    counts = None
    total = 0
    # only pull the labels out, so x is never copied into python
    dataset = dataset.map(
        lambda x, y: y[0] if isinstance(y, tuple) else y,
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if not batched:
        # iterating element by element is slow, count in chunks instead
        dataset = dataset.batch(1024)
    for y in dataset.as_numpy_iterator():
        if one_hot:
            y = y.reshape(-1, y.shape[-1])
            batch_counts = np.count_nonzero(y, axis=0)
            total += len(y)
            if combos is not None:
                unique_rows, row_counts = np.unique(y > 0, axis=0, return_counts=True)
                for row, count in zip(unique_rows, row_counts):
                    key = tuple(np.flatnonzero(row))
                    combos[key] = combos.get(key, 0) + int(count)
        else:
            y = np.asarray(y).reshape(-1).astype(np.int64)
            total += len(y)
            y = y[(y >= 0) & (y < num_labels)]
            batch_counts = np.bincount(y, minlength=num_labels)
        counts = batch_counts if counts is None else counts + batch_counts
    if counts is None:
        return dist, 0
    n = min(num_labels, len(counts))
    dist[:n] = counts[:n]
    return dist, total


def get_remappings(
    labels, excluded_labels, keep_excluded_in_extra=True, use_generic_bird=False
):
    extra_label_map = {}
    # remapped = {}
    re_dic = {}
    new_labels = labels.copy()
    # for l in new_labels:

    for excluded in excluded_labels:
        if excluded in new_labels:
            new_labels.remove(excluded)

    merge_v = list(RELABEL_MAP.values())
    logging.info("New labels are %s", new_labels)
    for k, v in RELABEL_MAP.items():
        if k in new_labels and v not in new_labels:
            if v in ["noise", "human"]:
                excluded_labels.append(k)
                if v == "noise":
                    # get_dataset remaps these to NOISE_TAG so the samples are kept
                    logging.info(
                        "%s isn't used as a label, kept as a noise only negative", k
                    )
                else:
                    logging.info("Excluding %s as %s isn't a label", k, v)
            else:
                new_labels.append(v)
    new_labels.sort()
    for label in RELABEL_MAP.keys():
        if label in new_labels and label not in merge_v:
            new_labels.remove(label)
            logging.info(
                "Removing from labels %s as is merged into another label", label
            )
    for l in labels:
        if l in excluded_labels:
            re_dic[l] = -1
            logging.info("Excluding %s", l)
        else:
            if l in RELABEL_MAP and RELABEL_MAP[l] in new_labels:
                logging.info("Re labeiling %s as %s", l, RELABEL_MAP[l])
                re_dic[l] = new_labels.index(RELABEL_MAP[l])
            else:
                re_dic[l] = new_labels.index(l)
    if not use_generic_bird:
        re_dic["bird"] = -1

    if not keep_excluded_in_extra:
        labels = new_labels

    for l in labels:
        if l in excluded_labels:
            continue
        remap_label = None

        if l in NOISE_LABELS:
            if "noise" in new_labels:
                remap_label = "noise"
        elif l in HUMAN_LABELS:
            if "human" in new_labels:
                remap_label = "human"
        elif l in OTHER_LABELS:
            if "other" in new_labels:
                remap_label = "other"
        elif l in ALL_BIRDS:
            if not use_generic_bird or l == "bird":
                continue
            if l in BIRD_TRAIN_LABELS:
                extra_label_map[l] = new_labels.index("bird")
            else:
                remap_label = "bird"
        else:
            continue
        if l == remap_label or remap_label is None:
            continue
        re_dic[l] = new_labels.index(remap_label)
        # del remapped[l]
    return (extra_label_map, re_dic, new_labels)


bird_mask = None


TAXONOMY = None


def load_species_taxonomy():
    """{ebird code: (category, report as)} from the ebird taxonomy"""
    global TAXONOMY
    if TAXONOMY is None:
        import csv

        TAXONOMY = {}
        path = Path(__file__).parent / "eBird_taxonomy_v2024.csv"
        with open(path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                TAXONOMY[row["SPECIES_CODE"]] = (row["CATEGORY"], row["REPORT_AS"])
    return TAXONOMY


def is_untrained_species(tag, table_remap):
    """A specific bird species that isn't trained on, so samples of it can be
    negatives. Not excluded labels, generic tags (spuh, slash, hybrid, or
    names like bird), or subspecies of a trained species. Also the generic
    UNTRAINED_GROUPS, and tags relabelled to an untrained species (e.g.
    domestic gragoo1 -> cangoo)"""
    if tag in EXCLUDED_LABELS:
        return False
    if tag in UNTRAINED_GROUPS:
        return True
    target = RELABEL_MAP.get(tag)
    if target is not None and target != tag:
        return table_remap.get(target, -1) < 0 and is_untrained_species(
            target, table_remap
        )
    taxon = load_species_taxonomy().get(tag)
    if taxon is None:
        return False
    category, report_as = taxon
    if category == "species":
        return True
    if category in ("issf", "form"):
        # a subspecies of a trained species is that species
        return table_remap.get(report_as, -1) < 0 and report_as not in EXCLUDED_LABELS
    return False


def use_soft_weights(args):
    """Whether training and validation datasets give keras a per label sample
    weight of 0 for soft labels. Keras can't use class weights as well"""
    return (
        not args.get("no_soft_weights", False)
        and args.get("one_hot", True)
        and not args.get("use_weighting", False)
        and not args.get("load_all_y", False)
    )


def get_dataset(dir, labels, global_epoch=None, **args):
    # global FMAX, MEL_WEIGHTS, FMIN, NFFT, BREAK_FREQ, N_MELS
    # if args.get("n_mels"):
    #     N_MELS = args.get("n_mels")

    #     MEL_WEIGHTS = mel_f(48000, N_MELS, FMIN, FMAX, NFFT, BREAK_FREQ)
    #     MEL_WEIGHTS = tf.constant(MEL_WEIGHTS)
    #     logging.info("Set mels to %s", N_MELS)
    # if args.get("fmin") is not None:
    #     FMIN = args.get("fmin", FMIN)
    #     FMAX = args.get("fmax", FMAX)
    #     logging.info("Using fmin and fmax %s %s", FMIN, FMAX)

    #     MEL_WEIGHTS = mel_f(48000, N_MELS, FMIN, FMAX, NFFT, BREAK_FREQ)
    #     MEL_WEIGHTS = tf.constant(MEL_WEIGHTS)
    # if args.get("n_fft") is not None:
    #     print(NFFT, "IS")
    #     NFFT = args.get("n_fft")
    #     logging.info("NFFT %s", NFFT)
    #     if NFFT < 2048:
    #         N_MELS = 96
    #         global DIMENSIONS
    #         mel_s = (N_MELS, 513)
    #         DIMENSIONS = (mel_s[0], mel_s[1], 1)
    #         logging.info("Lower mels as nfft is to low %s", N_MELS)
    #     MEL_WEIGHTS = mel_f(48000, N_MELS, FMIN, FMAX, NFFT, BREAK_FREQ)
    #     MEL_WEIGHTS = tf.constant(MEL_WEIGHTS)
    # if args.get("break_freq") is not None:
    #     BREAK_FREQ = args.get("break_freq")
    #     logging.info("Applied break freq %s", BREAK_FREQ)
    #     MEL_WEIGHTS = mel_f(48000, N_MELS, FMIN, FMAX, NFFT, BREAK_FREQ)
    #     MEL_WEIGHTS = tf.constant(MEL_WEIGHTS)
    # # always load raw audio so augmentations run on the waveform, raw_to_mel
    # # then builds the mel (magnitude for PCEN, power for MagTransform)
    args["load_raw"] = True
    pcen = args.get("pcen", False)
    dataset, noise_dataset, remapped, epoch_size, labels, extra_label_dic = (
        get_a_dataset(dir, labels, args)
    )
    args["epoch_size"] = epoch_size
    deterministic = args.get("deterministic", False)
    logging.info("Mapping raw to mel pcen %s", pcen)
    if args.get("augment", False):
        # if noise_dataset is not None:
        #     noise_class_id = labels.index("noise")
        #     # pair each batch with a batch of noise clips
        #     dataset = tf.data.Dataset.zip((dataset, noise_dataset))
        #     dataset = dataset.map(
        #         lambda batch, noise: (
        #             tf_batch_mix_real_noise(
        #                 batch[0], noise, batch[1], noise_class_id=noise_class_id
        #             ),
        #             batch[1],
        #         ),
        #         num_parallel_calls=tf.data.AUTOTUNE,
        #     )
        stage = args.get("benchmark_stage")
        if stage == "main":
            # benchmarking the main dataset alone, no augmentation or noise
            logging.info("Benchmark stage main, not augmenting")
            noise_dataset = None
            args = dict(args, no_roll=True, no_noise_mix=False)
        elif stage == "noise" and noise_dataset is not None:
            # benchmarking the noise stream alone, (noise, noise) so a batch
            # looks like (audio, label)
            logging.info("Benchmark stage noise, only the noise stream")
            if isinstance(noise_dataset, NoiseBank):
                bank = noise_dataset
                size = args.get("batch_size") or 32
                dataset = (
                    tf.data.Dataset.range(1)
                    .repeat()
                    .map(
                        lambda _: (bank.sample(size), bank.sample(size)),
                        num_parallel_calls=tf.data.AUTOTUNE,
                    )
                )
            else:
                dataset = noise_dataset.map(lambda n: (n, n))
            noise_dataset = None
            args = dict(args, no_roll=True, no_noise_mix=False)
        do_roll = not args.get("no_roll")
        if args.get("no_roll"):
            logging.info("Not rolling audio")
        mixing = noise_dataset is not None or args.get("no_noise_mix")
        mixup_mode = args.get("mixup_mode") or "lam"
        # XLA fuses the many whole batch passes into a few, about 2x faster on
        # the CPU. lam's random gamma isn't supported by XLA and nor are
        # string labels (e.g. load_all_y's ids)
        has_strings = any(
            spec.dtype == tf.string for spec in tf.nest.flatten(dataset.element_spec)
        )
        xla = (
            args.get("xla_augment")
            and not has_strings
            and not (mixing and mixup_mode == "lam")
        )
        logging.info("XLA compiling augmentation %s", xla)

        if not mixing:
            logging.info("No noise dataset, not mixing up")
            if do_roll:
                roll_fn = tf.function(
                    tf_batch_audio_roll.python_function, jit_compile=xla
                )
                dataset = dataset.map(
                    lambda audio, label: (roll_fn(audio), label),
                    num_parallel_calls=tf.data.AUTOTUNE,
                )
        else:
            logging.info(
                "Mixing up with bird mix prob %s mode %s db range %s gain range %s",
                args.get("bird_mix_prob", 0.25),
                mixup_mode,
                args.get("mixup_db_range", (-12.0, 0.0)),
                args.get("mixup_gain_range", (0.5, 0.7)),
            )

            if noise_dataset is None:
                # --no-noise-mix, bird mixup still runs with silence as noise
                logging.info("Not mixing in background noise")
                noise_mix_prob = 0.0
                zipped_dataset = dataset.map(
                    lambda audio, label: ((audio, label), tf.zeros_like(audio)),
                    num_parallel_calls=tf.data.AUTOTUNE,
                )
            elif isinstance(noise_dataset, NoiseBank):
                noise_mix_prob = 0.7
                bank = noise_dataset
                logging.info("Mixing noise from the noise bank")
                zipped_dataset = dataset.map(
                    lambda audio, label: (
                        (audio, label),
                        bank.sample(tf.shape(audio)[0]),
                    ),
                    num_parallel_calls=tf.data.AUTOTUNE,
                )
            else:
                noise_mix_prob = 0.7
                # 3. Zip them together into a triple-stream
                zipped_dataset = tf.data.Dataset.zip((dataset, noise_dataset))
            animal_index = -1
            if "animal" in labels:
                animal_index = labels.index("animal")
                logging.info("Applying animal based logic using index %s", animal_index)
            noise_index = labels.index("noise") if "noise" in labels else -1
            mix_negatives = args.get("mix_negatives", False)
            # labels not in this model (e.g. the kokako3 default) are skipped
            no_mix_idx = tuple(
                labels.index(l) for l in args.get("no_mix_labels") or [] if l in labels
            )
            if no_mix_idx:
                logging.info("Never bird mixing %s", args.get("no_mix_labels"))
            if args.get("animal_noise_gain") and animal_index >= 0:
                logging.info(
                    "Animal clips get background noise gain %s",
                    args.get("animal_noise_gain"),
                )
            logging.info("Bird mixup of clips with no label %s", mix_negatives)

            def augment(b1, bn):
                # roll each clip, then mix, as separate steps did before
                if do_roll:
                    b1 = (tf_batch_audio_roll.python_function(b1[0]), b1[1])
                return apply_raw_mixup(
                    b1,
                    bn,
                    alpha=0.2,
                    bird_mix_prob=args.get("bird_mix_prob", 0.25),
                    mixup_mode=mixup_mode,
                    mixup_db_range=tuple(args.get("mixup_db_range") or (-12.0, 0.0)),
                    mixup_gain_range=tuple(args.get("mixup_gain_range") or (0.5, 0.7)),
                    mixup_max_gain=args.get("mixup_max_gain") or 4.0,
                    noise_mix_prob=noise_mix_prob,
                    animal_class_idx=animal_index,
                    noise_class_idx=noise_index,
                    mix_negatives=mix_negatives,
                    no_mix_idx=no_mix_idx,
                    animal_noise_gain=(
                        tuple(args["animal_noise_gain"])
                        if args.get("animal_noise_gain")
                        else None
                    ),
                    exclusive_noise=args.get("add_noise_label", False),
                )

            augment_fn = tf.function(augment, jit_compile=xla)
            dataset = zipped_dataset.map(
                augment_fn,
                num_parallel_calls=tf.data.AUTOTUNE,
                deterministic=deterministic,
            )

    # with mel_in_model the model's MelSpectrogram layer (mellayer.py) makes
    # the mel and does spec augment on the GPU, so the dataset stays raw audio
    mel_in_model = args.get("mel_in_model", False)
    if args.get("debug"):
        logging.info("Not mapping to mel")
    elif mel_in_model:
        logging.info("Leaving raw audio for the model's mel layer")
    else:
        dataset = dataset.map(
            lambda x, y: raw_to_mel(x, y, pcen=pcen),
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=deterministic,
        )

    # spec augment needs the mel, debug leaves the raw audio
    if args.get("augment", False) and not args.get("debug") and not mel_in_model:
        dataset = dataset.map(
            lambda x, y: (tf_batch_spec_augment(x), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    if use_soft_weights(args) and not args.get("debug"):
        # keras takes (x, y, sample weight)
        dataset = dataset.map(
            lambda x, y: (x, y[0], y[1]),
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=deterministic,
        )
    # a bigger buffer covers batches that are slow to make, so the GPU doesn't
    # wait when the pipeline is fast enough on average
    prefetch = args.get("prefetch") or AUTOTUNE
    dataset = dataset.prefetch(buffer_size=prefetch)
    if args.get("tfdata_intra_op"):
        # ops in the pipeline's parallel maps each take this many threads,
        # 1 stops them oversubscribing the cpu (tf.data performance guide)
        options = tf.data.Options()
        options.threading.max_intra_op_parallelism = args["tfdata_intra_op"]
        dataset = dataset.with_options(options)
    return dataset, remapped, epoch_size, labels, extra_label_dic


AUTO_NOISE_DIR = "auto-noise"


def split_noise_files(dir, noise_dirs, mix_fraction=0.5, auto_fraction=1.0):
    """Split the noise records in <noise dir>/<split name> for each noise dir,
    as written by build.py (unless --no-noise-dataset), into files used for mixing into
    training audio and files added to the dataset as noise samples.

    Split by file, sorted so the split is the same every run. For train only
    auto_fraction of an auto-noise dir's files are used (every n'th, sorted)
    """
    filenames = []
    for noise_dir in noise_dirs:
        noise_files = tf.io.gfile.glob(str(Path(noise_dir) / dir.name / "*.tfrecord"))
        if (
            auto_fraction < 1
            and dir.name == "train"
            and Path(noise_dir).name == AUTO_NOISE_DIR
            and noise_files
        ):
            noise_files = sorted(noise_files)
            keep = max(1, int(round(len(noise_files) * auto_fraction)))
            step = len(noise_files) / keep
            noise_files = [noise_files[int(i * step)] for i in range(keep)]
            logging.info(
                "Using %s of the %s auto noise files (--auto-noise-fraction %s)",
                keep,
                len(tf.io.gfile.glob(str(Path(noise_dir) / dir.name / "*.tfrecord"))),
                auto_fraction,
            )
        logging.info(
            "Found noise files %s count: %s", noise_files[:1], len(noise_files)
        )
        filenames.extend(noise_files)
    filenames.sort()
    num_mix = int(round(len(filenames) * mix_fraction))
    if num_mix == 0:
        if mix_fraction > 0:
            raise ValueError(
                f"No noise records to mix from {len(filenames)} files in {noise_dirs} for {dir.name}"
            )
        logging.info("Using all %s noise files in the dataset", len(filenames))
        return [], filenames
    # every n'th file so both halves cover all the noise dirs
    step = len(filenames) / num_mix
    mix_i = {int(i * step) for i in range(num_mix)}
    mix_files = [f for i, f in enumerate(filenames) if i in mix_i]
    dataset_files = [f for i, f in enumerate(filenames) if i not in mix_i]
    logging.info(
        "Using %s noise files for mixing and %s in the dataset",
        len(mix_files),
        len(dataset_files),
    )
    return mix_files, dataset_files


def add_noise_samples(
    dataset, noise_files, count, fraction, num_labels, labels, args, combos, train=False
):
    """Add noise records to dataset, fraction of count (the number of samples in
    dataset), so the noise share is the same whatever the size of the noise
    dataset. Returns the dataset and the distribution and count of the added
    noise, combos is updated with the noise label combinations"""
    num_noise = int(round(count * fraction))
    # sorted then shuffled with a fixed seed so every run gets the same noise
    # files from all the noise dirs
    noise_files = sorted(noise_files)
    random.Random(0).shuffle(noise_files)
    noise_args = dict(args)
    # validation and test read in order so they get the same noise samples
    # every time, training reads in whatever order is fastest so the noise
    # samples taken can differ a little between epochs
    noise_args["deterministic"] = args.get("deterministic", False) or not train
    noise_dataset = load_dataset(noise_files, num_labels, labels, noise_args)
    noise_dataset = noise_dataset.take(num_noise)
    # only counts the noise, may be less than num_noise if there isn't enough
    noise_dist, num_noise = get_distribution(
        noise_dataset, num_labels, batched=False, combos=combos
    )
    logging.info(
        "Adding %s noise samples (%s of %s samples) from %s noise files",
        num_noise,
        fraction,
        count,
        len(noise_files),
    )
    if num_noise == 0:
        return dataset, noise_dist, num_noise
    # spread through the epoch, concatenating would put every noise sample at
    # the end, more than the later shuffle buffer can spread. The order is
    # exactly count dataset and num_noise noise picks shuffled afresh each
    # epoch, so the share is the same throughout (sample_from_datasets draws
    # each pick at random, so leaves a run of one kind once the other is used
    # up). Fixed seed for deterministic (eval) datasets
    seed = 0 if args.get("deterministic") else None

    def epoch_order(_):
        picks = tf.concat(
            [tf.zeros([count], tf.int64), tf.ones([num_noise], tf.int64)], axis=0
        )
        return tf.data.Dataset.from_tensor_slices(tf.random.shuffle(picks, seed=seed))

    # re-run each time the dataset is iterated, i.e. a new order each epoch
    order = tf.data.Dataset.range(1).flat_map(epoch_order)
    mixed = tf.data.Dataset.choose_from_datasets(
        [dataset, noise_dataset], order, stop_on_empty_dataset=False
    )
    return mixed, noise_dist, num_noise


def load_noise_dataset(filenames, num_labels, labels, args, excluded_tags=None):
    """Endless shuffled raw noise clips, for mixing into training audio.

    Clips are chosen by their tags, so this works whether or not noise is a
    label. A clip is kept only if every tag is a noise label not in
    excluded_tags or EXCLUDED_LABELS, and no tag remaps to a label other than
    noise, so mixing never adds another class's sound without its label
    """
    excluded_tags = list(excluded_tags or []) + EXCLUDED_LABELS
    allowed = [t for t in NOISE_LABELS if t not in excluded_tags]
    # e.g. rain when rain is its own label
    main_i = args["remap_table"].lookup(tf.constant(allowed)).numpy()
    allowed = [
        t
        for t, i in zip(allowed, main_i)
        if i in (-1, NOISE_TAG) or i == args.get("noise_index")
    ]
    logging.info("Mixing noise from tags %s", allowed)

    # allowed tags map to 0 and every other tag to 1, so a clip with any tag
    # that isn't allowed has 1 set and can be filtered out
    allowed_i, other_i = 0, 1
    noise_args = dict(args)
    noise_args["remap_table"] = tf.lookup.StaticHashTable(
        initializer=tf.lookup.KeyValueTensorInitializer(
            keys=tf.constant(allowed),
            values=tf.fill([len(allowed)], allowed_i),
        ),
        default_value=other_i,
        name="noise_remap",
    )
    noise_args["extra_table"] = tf.lookup.StaticHashTable(
        initializer=tf.lookup.KeyValueTensorInitializer(
            keys=tf.constant(["nonsense"]), values=tf.constant([-1])
        ),
        default_value=-1,
        name="noise_extra",
    )
    noise_args["noise_index"] = None
    # single label would argmax away the other tags
    noise_args["multi_label"] = True
    noise_dataset = load_dataset(list(filenames), num_labels, labels, noise_args)

    allowed_one_hot = tf.one_hot(allowed_i, num_labels, dtype=tf.int32)

    def is_pure_noise(wave, label):
        if isinstance(label, tuple):
            label = label[0]
        return tf.reduce_all(tf.equal(tf.cast(label, tf.int32), allowed_one_hot))

    noise_dataset = noise_dataset.filter(is_pure_noise)

    # only pull the tag text out, so the audio is never copied into python
    tag_counts = {}
    for tags in (
        noise_dataset.map(lambda wave, label: label[8]).batch(1024).as_numpy_iterator()
    ):
        for tag in tags:
            tag = tag.decode().replace("\n", "+")
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    total = sum(tag_counts.values())
    logging.info("Noise dataset has %s clips for mixing", total)
    for tag, count in sorted(tag_counts.items(), key=lambda kv: -kv[1]):
        logging.info(" for %s have %s", tag, count)
    if total == 0:
        # repeat on an empty dataset never returns
        raise ValueError(f"No noise clips to mix from {len(filenames)} files")

    # Drop labels, we only need raw wave arrays
    noise_dataset = noise_dataset.map(
        lambda wave, label: wave, num_parallel_calls=tf.data.AUTOTUNE
    )
    if args.get("noise_bank"):
        return NoiseBank(noise_dataset, total)
    if args.get("cache_noise"):
        # decode each clip once and keep it in memory (about 0.6 MB a clip),
        # otherwise every mixed sample reads, decompresses and parses a record
        logging.info(
            "Caching %s noise clips in memory, about %.1f GB",
            total,
            total * SR * 3 * 4 / 1e9,
        )
        noise_dataset = noise_dataset.cache()
    return noise_dataset.shuffle(buffer_size=1000).repeat()


class NoiseBank:
    """Every mixing noise clip decoded once into one float32 tensor (about
    0.6 MB a clip) in memory. Each batch gathers random rows from it inside the
    augment step, rather than zipping a second (shuffled, batched) dataset
    with the training data, which costs much more CPU than the copy itself"""

    def __init__(self, noise_dataset, count):
        clips = None
        filled = 0
        for batch in noise_dataset.batch(256).as_numpy_iterator():
            if clips is None:
                clips = np.empty((count, batch.shape[1]), dtype=np.float32)
            clips[filled : filled + len(batch)] = batch
            filled += len(batch)
        if filled == 0:
            raise ValueError("No noise clips for the noise bank")
        logging.info(
            "Noise bank of %s clips, %.1f GB", filled, clips[:filled].nbytes / 1e9
        )
        with tf.device("/CPU:0"):
            self.clips = tf.Variable(clips[:filled], trainable=False, name="noise_bank")
        self.count = filled

    def sample(self, batch_size):
        """[batch_size, samples] random clips, with replacement"""
        index = tf.random.uniform([batch_size], 0, self.count, dtype=tf.int32)
        return tf.gather(self.clips, index)


def get_a_dataset(dir, labels, args):

    extra_label_dic = args.get("extra_label_map")
    remapped = args.get("remapped_labels", [])
    excluded_labels = args.get("excluded_labels", [])
    use_generic_bird = args.get("use_generic_bird", False)
    if extra_label_dic is None:
        extra_label_dic, remapped, labels = get_remappings(
            labels, excluded_labels, use_generic_bird=use_generic_bird
        )
        for k, v in remapped.items():

            logging.info("Remapping %s to %s", k, " nothing " if v == -1 else labels[v])
        logging.info(
            "Remapped %s extra mapping %s new labels %s Use gen bird %s",
            remapped,
            extra_label_dic,
            labels,
            use_generic_bird,
        )
    else:
        logging.info(
            "Load with predefined extra label dic %s remapped %s excluded %s",
            extra_label_dic,
            remapped,
            excluded_labels,
        )
    # noise tags get NOISE_TAG rather than -1 so noise only samples aren't
    # filtered out as excluded
    table_remap = dict(remapped)
    if "noise" not in labels:
        for tag in NOISE_LABELS:
            # excluded labels stay -1 so their samples are dropped
            if tag not in EXCLUDED_LABELS and table_remap.get(tag, -1) == -1:
                table_remap[tag] = NOISE_TAG
    if not args.get("drop_untrained", False):
        untrained = [
            tag
            for tag, i in table_remap.items()
            if i == -1 and is_untrained_species(tag, table_remap)
        ]
        for tag in untrained:
            table_remap[tag] = UNTRAINED_TAG
        logging.info(
            "Using %s untrained species as negatives %s", len(untrained), untrained
        )
    # lookups from tag to label index, passed to read_tfrecord through args
    args["remap_table"] = tf.lookup.StaticHashTable(
        initializer=tf.lookup.KeyValueTensorInitializer(
            keys=tf.constant(list(table_remap.keys())),
            values=tf.constant(list(table_remap.values())),
        ),
        default_value=tf.constant(-1),
        name="remapped_y",
    )
    args["noise_index"] = labels.index("noise") if "noise" in labels else None

    # extra tags, since we have multi label problem, morepork is a bird and morepork
    # cat is a cat but also "noise"
    # extra_label_map["-10"] = -10
    if len(extra_label_dic) == 0:
        # seems to need something
        extra_label_dic["nonsense"] = 1
    args["extra_table"] = tf.lookup.StaticHashTable(
        initializer=tf.lookup.KeyValueTensorInitializer(
            keys=tf.constant(list(extra_label_dic.keys())),
            values=tf.constant(list(extra_label_dic.values())),
        ),
        default_value=tf.constant(-1),
        name="extra_label_map",
    )

    num_labels = len(labels)
    logging.info("Loading tf records from %s", dir)
    filenames = tf.io.gfile.glob(str(dir / "*.tfrecord"))

    if args.get("second_dir") is not None:
        second_dir = Path(args.get("second_dir"))

        second_filenames = tf.io.gfile.glob(str(second_dir / "*.tfrecord"))
        logging.info(
            "Loading second files %s count: %s",
            second_filenames[:1],
            len(second_filenames),
        )
        if len(second_filenames) == 0:
            # otherwise it silently trains or evaluates without it
            raise ValueError(f"No tfrecords in second dataset dir {second_dir}")

        filenames.extend(second_filenames)
        # datasets.append(second_ds)
    else:
        logging.info("Not using second dataset")

    dataset_3 = None
    if args.get("human_dir") is not None:
        second_dir = Path(args.get("human_dir"))

        second_filenames = tf.io.gfile.glob(str(second_dir / "*.tfrecord"))
        # this wont work with mix up unless you choose the same files
        random.shuffle(second_filenames)
        reduce_by = 0.03
        second_files = int(len(second_filenames) * reduce_by)
        second_filenames = second_filenames[:second_files]

        logging.info(
            "Loading human files %s count: %s",
            second_filenames[:1],
            len(second_filenames),
        )
        filenames.extend(second_filenames)

    if args.get("extra_datasets") is not None:
        for dataset in args["extra_datasets"]:

            dataset_dir = Path(dataset) / dir.name

            extra_files = tf.io.gfile.glob(str(dataset_dir / "*.tfrecord"))
            random.shuffle(extra_files)

            logging.info(
                "Loading extra ds files %s count: %s",
                extra_files[:1],
                len(extra_files),
            )
            filenames.extend(extra_files)

    noise_mix_files = None
    noise_sample_files = None
    if args.get("noise_dirs"):
        if args.get("augment", False) and args.get("noise_share"):
            # every noise file is used both for mixing and as noise only
            # samples, the samples go straight in with the training files so
            # they are shuffled and counted with them and all are used
            _, all_noise_files = split_noise_files(
                dir, args["noise_dirs"], 0, args.get("auto_noise_fraction", 1.0)
            )
            noise_mix_files = None if args.get("no_noise_mix") else all_noise_files
            if not args.get("no_noise_samples"):
                logging.info(
                    "Sharing %s noise files for mixing and as noise samples",
                    len(all_noise_files),
                )
                filenames.extend(all_noise_files)
        elif args.get("augment", False):
            # most noise is mixed into training audio, the rest are noise only
            # samples with an empty label
            noise_mix_files, noise_sample_files = split_noise_files(
                dir,
                args["noise_dirs"],
                args.get("noise_mix_fraction", 0.8),
                args.get("auto_noise_fraction", 1.0),
            )
            noise_fraction = args.get("noise_train_fraction", 0.05)
            if args.get("no_noise_mix"):
                noise_mix_files = None
            if args.get("no_noise_samples"):
                noise_sample_files = None
        elif dir.name == "train":
            logging.info("Not augmenting so not using noise files for training")
        else:
            # validation and test get noise only samples to check for false positives
            _, noise_sample_files = split_noise_files(dir, args["noise_dirs"], 0)
            noise_fraction = args.get("noise_eval_fraction", 0.1)

    logging.info("Loading %s files from %s", len(filenames), dir)

    load_args = args
    if dir.name == "test" and args.get("drop_tracks"):
        # the test set is never filtered by a drop list, so it stays the same
        # whatever list a model trained with
        logging.info("Not applying --drop-tracks to the test set")
        load_args = dict(args, drop_tracks=None)
    if dir.name == "test" and args.get("label_sources"):
        # nor by where labels came from
        logging.info("Not applying --label-sources to the test set")
        load_args = dict(load_args, label_sources=None)
    dataset = load_dataset(filenames, num_labels, labels, load_args)
    if args.get("only_labels"):
        # e.g. to evaluate a few labels on a large split quickly, keep only
        # samples with one of these labels
        keep = [labels.index(l) for l in args["only_labels"]]
        logging.info("Only keeping samples with %s", args["only_labels"])

        def has_label(x, y):
            label = y[0] if isinstance(y, (tuple, list)) else y
            return tf.reduce_any(tf.gather(label, keep) > 0)

        dataset = dataset.filter(has_label)
    epoch_size = args.get("epoch_size")
    dist = None
    combos = {}
    if (
        args.get("benchmark_pipeline")
        or args.get("benchmark_model")
        or args.get("benchmark_model_stream")
    ) and (epoch_size is None):
        # counting reads the whole dataset, a benchmark only needs a rough
        # size for how many noise samples to add
        epoch_size = 250000
        logging.info("Benchmarking, not counting labels, using size %s", epoch_size)
    if noise_sample_files:
        if epoch_size is None:
            # the noise added depends on the number of samples, so get the
            # distribution now and add the noise to it rather than counting again
            dist, epoch_size = get_distribution(
                dataset,
                num_labels,
                batched=False,
                one_hot=args.get("one_hot", True),
                combos=combos,
            )
        dataset, noise_dist, num_noise = add_noise_samples(
            dataset,
            noise_sample_files,
            epoch_size,
            noise_fraction,
            num_labels,
            labels,
            args,
            combos,
            train=dir.name == "train",
        )
        if dist is not None:
            dist += noise_dist
        epoch_size += num_noise
    # to be adjusted
    # xeno_files = Path("/data/audio-data/xenocanto/xeno-training-data/")
    # xeno_files = xeno_files / dir.name
    # do_xeno = False
    # if do_xeno and xeno_files.exists() and dir.name != "test":
    #     logging.info("Xeno files %s", xeno_files)
    #     xeno_files = tf.io.gfile.glob(str(xeno_files / "*.tfrecord"))
    #     logging.info("Loading xeno files %s", xeno_files)
    #     filenames.extend(xeno_files)

    deterministic = args.get("deterministic", False)

    if args.get("debug"):
        if args.get("debug_bird"):
            logging.info("Debugging on %s", args.get("debug_bird"))
            debug_i = labels.index(args.get("debug_bird"))
            debug_mask = np.zeros(num_labels, dtype=np.float32)
            debug_mask[debug_i] = 1

            debug_mask = tf.constant(debug_mask, dtype=tf.float32)
            debug_filter = lambda x, y: tf.math.reduce_all(
                tf.math.equal(y[0], debug_mask)
            )
            dataset = dataset.filter(debug_filter)
        if args.get("signal_less_than") is not None:
            logging.info(
                "Getting tracks with signal less than %s", args.get("signal_less_than")
            )
            less_than = lambda x, y: tf.math.less(y[2], args.get("signal_less_than"))
            dataset = dataset.filter(less_than)
        batch_size = args.get("batch_size", None)
        if args.get("cache", False):
            dataset = dataset.cache()

        if batch_size is not None:
            dataset = dataset.batch(batch_size, drop_remainder=False)
        if args.get("load_raw", False):
            logging.info("Normalizing input")
            dataset = dataset.map(lambda x, y: normalize(x, y))
        logging.info("Returning debug data")

        return dataset, None, remapped, None, labels, extra_label_dic

    if not args.get("load_all_y", False):
        if use_soft_weights(args):
            # (label, weight) with 0 weight for soft labels, which may or may not
            # be in the sample, get_dataset gives these to keras as sample
            # weights so they are left out of the loss and weighted metrics
            dataset = dataset.map(
                lambda x, y: (x, (y[0], 1.0 - y[9])),
                num_parallel_calls=tf.data.AUTOTUNE,
                deterministic=deterministic,
            )
        else:
            dataset = dataset.map(
                lambda x, y: (x, y[0]),
                num_parallel_calls=tf.data.AUTOTUNE,
                deterministic=deterministic,
            )

    if args.get("cache", False) or dir.name != "train":
        logging.info("Caching to mem")
        dataset = dataset.cache()
    if args.get("shuffle", True):
        dataset = dataset.shuffle(
            4096, reshuffle_each_iteration=args.get("reshuffle", True)
        )
    logging.info("Loss fn is %s", args.get("loss_fn"))

    if epoch_size is None:
        dist, epoch_size = get_distribution(
            dataset,
            num_labels,
            batched=False,
            one_hot=args.get("one_hot", True),
            combos=combos,
        )

    if dist is not None:
        for l, d in zip(labels, dist):
            logging.info(f" for {l} have {d}")
    if len(combos) > 0:
        logging.info("Label combinations:")
        for key, count in sorted(combos.items(), key=lambda kv: -kv[1]):
            combo = "+".join(labels[i] for i in key) if len(key) > 0 else "none"
            logging.info(f" for {combo} have {count}")

    if args.get("label_cap") and dir.name == "train":
        if dist is None:
            combos = {}
            dist, _ = get_distribution(
                dataset, num_labels, batched=False, combos=combos
            )
        dataset, epoch_size = cap_labels(
            dataset, labels, dist, combos, epoch_size, args["label_cap"]
        )

    noise_dataset = None
    if noise_mix_files is not None:
        noise_dataset = load_noise_dataset(
            noise_mix_files,
            num_labels,
            labels,
            args,
            excluded_tags=args.get("noise_excluded_tags"),
        )

    batch_size = args.get("batch_size", None)
    if batch_size is not None:
        dataset = dataset.batch(
            batch_size, drop_remainder=args.get("drop_remainder", False)
        )
        if noise_dataset is not None and not isinstance(noise_dataset, NoiseBank):
            noise_dataset = noise_dataset.batch(
                batch_size, drop_remainder=args.get("drop_remainder", False)
            )

    return dataset, noise_dataset, remapped, epoch_size, labels, extra_label_dic


def spectrogram_to_mel(spectrogram, pcen=False):
    """Takes a (2049, 513) stft magnitude and returns a (mels, 513, 3) mel spectrogram.

    With pcen the mels are left as magnitude for the PCEN layer in the model,
    otherwise they are power, for the MagTransform layer in the model.
    """
    # conver to power
    if not pcen:
        spectrogram = tf.math.pow(spectrogram, 2)
        # if doing mix up needs to happen here

    # [mels, time]
    spectrogram = tf.tensordot(MEL_WEIGHTS, spectrogram, 1)
    # power db
    spectrogram = tf.expand_dims(spectrogram, axis=-1)

    # spectrogram = tf.math.log10(spectrogram+tf.keras.backend.epsilon())
    # no db or normalizing, the model compresses with PCEN or MagTransform
    # spectrogram = power_to_db(spectrogram)
    # spectrogram = normalize_acoustic_fixed(spectrogram)
    if pcen:
        logging.info("Doing PCEN leaving spect as magnitude")
    else:
        # spectrogram = power_to_root_compressed(spectrogram)

        logging.info("Leaving spect as power for MagTransform")
    # if not pcen and "efficientnet" in model_name:
    #     logging.info("Repeating last dim for efficient net")
    spectrogram = tf.repeat(spectrogram, 3, 2)
    return spectrogram


@tf.function
def read_tfrecord(
    example,
    num_labels,
    one_hot=True,
    filter_freq=False,
    random_butter=0,
    only_features=False,
    features=False,
    multi=True,
    load_raw=True,
    remap_table=None,
    extra_table=None,
    noise_index=None,
    exclusive_noise=False,
):
    """remap_table and extra_table map each tag to a label index (-1 for none),
    as built in get_a_dataset. With exclusive_noise the noise label is only
    set when no other label is, e.g. morepork + wind is just morepork"""
    tfrecord_format = {"audio/class/text": tf.io.FixedLenFeature((), tf.string)}
    tfrecord_format["audio/class/ebird"] = tf.io.FixedLenFeature((), tf.string)
    # other birds in the sample's clip, birdnet found the secondary ones in the
    # sample, the soft ones it didn't so they may not be in it. Missing from
    # older records
    tfrecord_format["audio/secondary"] = tf.io.FixedLenFeature(
        (), tf.string, default_value=""
    )
    tfrecord_format["audio/softtags"] = tf.io.FixedLenFeature(
        (), tf.string, default_value=""
    )

    tfrecord_format["audio/rec_id"] = tf.io.FixedLenFeature((), tf.string)
    tfrecord_format["audio/track_id"] = tf.io.FixedLenFeature((), tf.string)
    tfrecord_format["audio/low_sample"] = tf.io.FixedLenFeature((), tf.int64)
    tfrecord_format["audio/start_s"] = tf.io.FixedLenFeature((), tf.float32)

    tfrecord_format["audio/lat"] = tf.io.FixedLenFeature((), tf.float32)
    tfrecord_format["audio/lng"] = tf.io.FixedLenFeature((), tf.float32)

    if not only_features:
        logging.info("Loading sft audio")

        if load_raw:
            tfrecord_format["audio/raw"] = tf.io.FixedLenFeature(
                (48000 * 3), tf.float32
            )
        else:
            tfrecord_format["audio/spectrogram"] = tf.io.FixedLenFeature(
                (2049 * 513), tf.float32
            )
        if filter_freq:
            tfrecord_format["audio/buttered"] = tf.io.FixedLenFeature(
                (2049 * 513), tf.float32, default_value=tf.zeros((2049 * 513))
            )

    if features or only_features:
        tfrecord_format["audio/short_f"] = tf.io.FixedLenFeature(
            (68 * 60), tf.float32, default_value=tf.zeros((68 * 60))
        )
        tfrecord_format["audio/mid_f"] = tf.io.FixedLenFeature(
            (136 * 3), tf.float32, default_value=tf.zeros((136 * 3))
        )

    tfrecord_format["audio/signal_percent"] = tf.io.FixedLenFeature((), tf.float32)

    example = tf.io.parse_single_example(example, tfrecord_format)
    low_sample = tf.cast(example["audio/low_sample"], tf.int64)
    start_s = tf.cast(example["audio/start_s"], tf.float32)

    # else:
    #     print("Labels was ",labels)
    #     labels = tf.reduce_max(labels)
    #     print("Labels becomes ",labels)
    embed_preds = None
    if load_raw:
        spectrogram = example["audio/raw"]
        # peak normalise each sample as training (end of apply_raw_mixup) and
        # predict_utils do, older builds stored the audio as recorded
        peak = tf.reduce_max(tf.abs(spectrogram))
        spectrogram = spectrogram / tf.maximum(peak, 1e-6)

    elif not only_features:
        buttered = example["audio/buttered"] if filter_freq else None
        if filter_freq and tf.math.count_nonzero(buttered) > 0:
            if random_butter > 0:
                rand = tf.random.uniform((), 0, 1)
                # do butter pass 3/5ths of the time
                spectrogram = tf.cond(
                    rand <= random_butter,
                    lambda: tf.identity(example["audio/buttered"]),
                    lambda: tf.identity(example["audio/spectrogram"]),
                )
            else:
                logging.info("USing buttered")
                spectrogram = example["audio/buttered"]
        else:

            spectrogram = example["audio/spectrogram"]
        spectrogram = tf.reshape(spectrogram, (2049, 513))

    if features or only_features:
        short_f = example["audio/short_f"]
        mid_f = example["audio/mid_f"]
        # if only_features:
        # spectrogram = tf.concat((short_f, mid_f), axis=0)
        #     # mid_f = tf.reshape(mid_f, (136, 3))
        #     # short_f = tf.reshape(short_f, (68, 60))

        #     # raw = (short_f, mid_f)
        # else:
        mid_f = tf.reshape(mid_f, (136, 3))
        short_f = tf.reshape(short_f, (68, 60))
        if only_features:
            print("ONLY FEATURES")
            spectrogram = (short_f, mid_f)
        else:
            spectrogram = (spectrogram, short_f, mid_f)
        # raw = tf.expand_dims(raw, axis=0)
    # label = tf.cast(example["audio/class/label"], tf.int32)
    label = tf.cast(example["audio/class/ebird"], tf.string)

    split_labels = tf.strings.split(label, sep="\n")
    labels = remap_table.lookup(split_labels)
    extra = extra_table.lookup(split_labels)
    # tags that are excluded (or unknown) map to -1 and are dropped
    lost_tag = tf.reduce_any(tf.logical_and(labels == -1, extra == -1))
    untrained_bird = tf.reduce_any(labels == UNTRAINED_TAG)
    if multi:

        labels = tf.concat([labels, extra], axis=0)
    if one_hot:
        label = tf.reduce_max(tf.one_hot(labels, num_labels, dtype=tf.int32), axis=0)
        if noise_index is not None:
            # e.g. wind + excluded bird would otherwise train as pure noise,
            # zero the label so it is filtered out
            noise_only = tf.logical_and(
                label[noise_index] > 0, tf.math.count_nonzero(label) == 1
            )
            label = tf.where(
                tf.logical_and(lost_tag, noise_only), tf.zeros_like(label), label
            )
        if not multi:
            logging.info("Choosing only one label as not multi")
            if tf.math.count_nonzero(label) == 0:
                # if all normal labels are excluded choose an extra one
                label = tf.reduce_max(
                    tf.one_hot(extra, num_labels, dtype=tf.int32), axis=0
                )
            if tf.math.count_nonzero(label) == 0:
                label = tf.zeros(num_labels, dtype=tf.int32)
            else:
                max_l = tf.argmax(label)
                label = tf.one_hot(max_l, num_labels, dtype=tf.int32)
        # empty because a tag was excluded rather than only having noise tags,
        # make the label negative so it is filtered out
        if noise_index is not None:
            # an untrained bird is in the sample so it isn't just noise
            label = tf.where(
                untrained_bird,
                label * (1 - tf.one_hot(noise_index, num_labels, dtype=tf.int32)),
                label,
            )
            if exclusive_noise:
                not_noise = 1 - tf.one_hot(noise_index, num_labels, dtype=tf.int32)
                has_other = tf.reduce_any(label * not_noise > 0)
                label = tf.where(has_other, label * not_noise, label)
        excluded = tf.logical_and(lost_tag, tf.math.count_nonzero(label) == 0)
        label = tf.where(excluded, -tf.ones_like(label), label)

        # unknown or excluded secondary tags look up -1, a zero one hot
        def tags_hot(tags):
            tags = tf.strings.split(tags, sep="\n")
            # no tags splits to [""], which tables with another default (e.g.
            # the noise mixing table) would turn into a label
            tags = tf.boolean_mask(tags, tf.strings.length(tags) > 0)
            ids = remap_table.lookup(tags)
            # sum not max, max of no tags is the int minimum
            hot = tf.reduce_sum(tf.one_hot(ids, num_labels, dtype=tf.int32), axis=0)
            return tf.minimum(hot, 1)

        secondary_hot = tags_hot(example["audio/secondary"])
        if multi:
            # secondaries are only added to kept samples, e.g. a weta clip with
            # morepork as secondary is still dropped when weta is excluded
            label = tf.where(excluded, label, tf.maximum(label, secondary_hot))
        # a tag that is also a label isn't soft
        soft_label = tags_hot(example["audio/softtags"]) * tf.cast(label <= 0, tf.int32)
        # labels that are only in the sample as a secondary tag, a label that
        # is also a primary tag (e.g. of an overlapping track) isn't secondary
        primary_hot = tf.reduce_sum(
            tf.one_hot(labels, num_labels, dtype=tf.int32), axis=0
        )
        secondary_label = secondary_hot * tf.cast(primary_hot <= 0, tf.int32)
        if embed_preds is not None:
            embed_preds = tf.reduce_max(
                tf.one_hot(embed_preds, num_labels, dtype=tf.int32), axis=0
            )
    else:
        # pretty sure this is wrong but never used
        logging.error("Don't think non one hot works please check")
        label = labels
        soft_label = tf.zeros(num_labels, tf.int32)
        secondary_label = tf.zeros(num_labels, tf.int32)
    signal_percent = example["audio/signal_percent"]

    label = tf.cast(label, tf.float32)
    possible_labels = tf.ones(label.shape, tf.float32)

    lat = example["audio/lat"]
    lng = example["audio/lng"]
    # if label has no specific bird in it and has generic bird, weight differently
    if not tf.math.reduce_any(
        tf.math.logical_and(
            tf.cast(label, tf.bool), tf.cast(SPECIFIC_BIRD_MASK, tf.bool)
        )
    ) and tf.math.reduce_any(
        tf.math.logical_and(
            tf.cast(label, tf.bool), tf.cast(GENERIC_BIRD_MASK, tf.bool)
        )
    ):
        if lat == 0 or lng == 0:
            possible_labels = NZ_BIRD_LOSS_WEIGHTING
        elif (
            lat <= NZ_BOX[1]
            and lat >= NZ_BOX[3]
            and lng >= NZ_BOX[0]
            and lng <= NZ_BOX[2]
        ):
            possible_labels = NZ_BIRD_LOSS_WEIGHTING
        else:
            possible_labels = BIRD_WEIGHTING

    return spectrogram, (
        label,
        embed_preds,
        signal_percent,
        # min_freq,
        # max_freq,
        example["audio/rec_id"],
        example["audio/track_id"],
        possible_labels,
        low_sample,
        start_s,
        tf.cast(example["audio/class/text"], tf.string),
        # 1 for labels that may be in the sample, e.g. to leave out of the loss
        tf.cast(soft_label, tf.float32),
        # 1 for labels that are only a secondary tag, e.g. to evaluate apart
        tf.cast(secondary_label, tf.float32),
    )


def class_func(features, label):
    label = tf.argmax(label)
    return label


from collections import Counter


def calc_mean():
    datasets = ["training-data"]
    filenames = []
    labels = set()
    for d in datasets:
        # file = "/home/gp/cacophony/classifier-data/thermal-training/cp-training/training-meta.json"
        file = f"./{d}/training-meta.json"
        with open(file, "r") as f:
            meta = json.load(f)
        labels.update(meta.get("labels", []))
        # print("loaded labels", labels)
        # species_list = ["bird", "human", "rain", "other"]

        # filenames = tf.io.gfile.glob(f"./training-data/validation/*.tfrecord")
        filenames.extend(tf.io.gfile.glob(f"./{d}/test/*.tfrecord"))
        filenames.extend(tf.io.gfile.glob(f"./{d}/train/*.tfrecord"))

        filenames.extend(tf.io.gfile.glob(f"./{d}/validation/*.tfrecord"))
    labels.add("bird")
    labels.add("noise")
    labels = list(labels)

    labels.sort()
    resampled_ds, remapped = get_dataset(
        # dir,
        filenames,
        labels,
        batch_size=32,
        augment=False,
        resample=False,
        # preprocess_fn=tf.keras.applications.inception_v3.preprocess_input,
    )
    resampled_ds = resampled_ds.unbatch()
    data = [x for x, y in resampled_ds]
    data = np.array(data)

    # print(np.mean(data, axis=0).shape)
    # print(np.std(data, axis=0).shape)
    # mel_m = tf.reduce_mean(data, axis=0)
    zvals = {"mean": np.mean(data, axis=0), "std": np.std(data, axis=0)}
    zvals["mean"] = zvals["mean"].tolist()
    zvals["std"] = zvals["std"].tolist()

    with open("zvalues.txt", "w") as f:
        json.dump(zvals, f, indent=4)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=None,
        help="Model to load and do preds",
    )
    parser.add_argument(
        "dir",
        help="Dataset dir",
    )
    parser.add_argument(
        "--only-features", default=False, action="count", help="Train on features"
    )
    parser.add_argument(
        "--multi-label", type=str2bool, default=True, help="Multi label"
    )
    parser.add_argument(
        "--use_bird_tags",
        default=False,
        action="count",
        help="Use tracks of generic bird tags ( without specific birds) in training",
    )
    parser.add_argument(
        "--noise-dirs",
        nargs="+",
        default=None,
        help="Noise record dirs to mix into the audio, each containing a dir "
        "matching the dataset split e.g. training-data/noise from build.py (unless --no-noise-dataset)",
    )
    parser.add_argument(
        "--auto-noise-fraction",
        type=float,
        default=1.0,
        help="Fraction of the training records of --noise-dirs named auto-noise "
        "(build_auto_noise.py) to use, by file",
    )
    parser.add_argument(
        "--extra-dirs",
        dest="extra_datasets",
        nargs="+",
        default=None,
        help="Extra record dirs added to the main dataset, each containing a "
        "training-meta.json and train/validation dirs e.g. training-data/animal "
        "from otherdata.py --csv",
    )
    parser.add_argument(
        "--pcen",
        default=False,
        action="store_true",
        help="Build mels as magnitude for PCEN rather than power",
    )
    parser.add_argument(
        "--augment",
        default=False,
        action="store_true",
        help="Apply training augmentations (roll, noise mixing, spec augment)",
    )
    args = parser.parse_args()
    return args


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def debug_labels(dataset, labels):
    mapped = {}
    for l in labels:
        mapped[l] = set()
    for x, batch_y in dataset:
        y_true = batch_y[0]
        # text tags, before the soft labels
        y_label = batch_y[8]
        for y_t, y_l in zip(y_true, y_label):
            text_label = y_l.numpy().decode("utf8")
            summed = np.sum(y_t)
            if summed > 1:
                print("Multiple labels", y_t, text_label)
                continue
            max_i = tf.argmax(y_t)
            lbl = labels[max_i]
            mapped[lbl].add(text_label)
    for k, v in mapped.items():
        print(f"{k} = {v}")
    # print("Mapped labels are ",mapped)


# test stuff
def main():
    init_logging()
    args = parse_args()
    d = Path(args.dir)

    filenames = []
    labels = set()
    tf_dir = Path(d)
    # file = "/home/gp/cacophony/classifier-data/thermal-training/cp-training/training-meta.json"
    file = tf_dir.parent / "training-meta.json"
    with file.open("r") as f:
        meta = json.load(f)
    if "ebird_ids" in meta:
        labels.update(meta.get("ebird_ids", []))
    else:
        labels.update(meta.get("labels", []))

    if args.extra_datasets:
        for extra_ds in args.extra_datasets:
            logging.info("Loading extra metadata %s", extra_ds)
            file = Path(extra_ds) / "training-meta.json"
            with file.open("r") as f:
                extra_meta = json.load(f)
            labels.update(extra_meta.get("labels", []))
        # labels.add("bird")
    # labels.add("noise")
    # labels = list(labels)
    set_specific_by_count(meta)
    excluded_labels = get_excluded_labels(labels)
    remapped_labels = None
    extra_label_map = None
    labels = list(labels)
    labels.sort()
    fmin = FMIN
    fmax = FMAX

    show_all = False
    if show_all:
        remapped_labels = {}
        for i, l in enumerate(labels):
            remapped_labels[l] = i
        extra_label_map = {}
    if args.model:
        file = Path(args.model).parent / "metadata.txt"
        with file.open("r") as f:
            model_meta = json.load(f)
        labels = model_meta["labels"]
        excluded_labels = model_meta.get("excluded_labels")
        remapped_labels = model_meta.get("remapped_labels")
        extra_label_map = model_meta.get("extra_label_map")
        fmin = model_meta.get("fmin", FMIN)
        fmax = model_meta.get("fmax", FMAX)
    elif args.only_features:
        merge_labels = {}
        excluded_labels = []
        for l in labels:
            if l == "bird":
                continue
            if l in BIRD_TRAIN_LABELS or l in ALL_BIRDS:
                print("Setting", l, " to bird")
                merge_labels[l] = "bird"
            elif l in ANIMAL_LABELS:
                merge_labels[l] = "animal"
            elif l == "insect":
                continue
                # merge_labels[l] = "insect"
            elif l in NOISE_LABELS:
                merge_labels[l] = "noise"
            elif l in HUMAN_LABELS:
                merge_labels[l] = "human"
        set_merge_labels(merge_labels)
        args.use_bird_tags = True

    global_epoch = tf.Variable(0, name="global_epoch", trainable=True, dtype=tf.int32)

    dataset, remapped, _, labels, _ = get_dataset(
        tf_dir,
        labels,
        deterministic=True,
        batch_size=32,
        excluded_labels=excluded_labels,
        remapped_labels=remapped_labels,
        extra_label_map=extra_label_map,
        multi_label=args.multi_label,
        use_bird_tags=args.use_bird_tags,
        load_all_y=True,
        shuffle=False,
        n_fft=4096,
        only_features=args.only_features,
        cache=True,
        augment=args.augment,
        noise_dirs=args.noise_dirs,
        extra_datasets=args.extra_datasets,
        pcen=args.pcen,
        # signal_less_than = 0.1
    )

    preds = None
    if args.model is not None:
        model_path = Path(args.model)
        if model_path.is_dir():
            model_path = model_path / f"{model_path.stem}.keras"
        model = tf.keras.models.load_model(
            str(model_path),
            compile=False,
        )
        model.load_weights(model_path.parent / "val_categorical_accuracy.weights.h5")
        logging.info("LOading model with val acc %s", args.model)
        model.trainable = False
        model.summary()
        # true_categories = [y[0] if isinstance(y, tuple) else y for x, y in dataset]
        # true_categories = tf.concat(true_categories, axis=0)
        preds = model.predict(
            dataset.map(
                lambda x, y: (x, y[0]),
                num_parallel_calls=tf.data.AUTOTUNE,
                deterministic=True,
            )
        )
        index = 0
        total_more = 0
        correct = 0
        for _, y_b in dataset:

            recs = y_b[3]
            tracks = y_b[4]
            starts = y_b[7]
            y_true = y_b[0]
            for y, rec, track, start in zip(y_true, recs, tracks, starts):
                pred = preds[index]
                max_i = tf.argmax(pred)
                conf = pred[max_i]
                p_label = labels[max_i]
                y_true = tf.argmax(y)
                y_label = labels[y_true]

                index += 1
                if y_label != tf.constant("morepork"):
                    continue

                total_more += 1
                rec = rec.numpy().decode("utf8")
                track = track.numpy().decode("utf8")
                start = start.numpy()
                if max_i != y_true:
                    print(
                        f"{y_label} predicted as {p_label} with {round(100*conf)}% id: {rec}-{track} at {start}"
                    )
                else:
                    correct += 1
        # filenames.extend(tf.io.gfile.glob(f"{d}/test/**/*.tfrecord"))
        print("Correct out of total ", correct, " / ", total_more)
    # return
    global NZ_BIRD_LOSS_WEIGHTING, BIRD_WEIGHTING, SPECIFIC_BIRD_MASK, GENERIC_BIRD_MASK

    # dist, _ = get_distribution(dataset, len(labels), batched=True, one_hot=True)
    # print("Dist is ", dist)
    # for l, d in zip(labels, dist):
    #     print(f"{l} has {d}")

    # return
    for e in range(1):
        batch = 0
        global_epoch.assign(e)
        print("EPOCH", e)
        for x, y in dataset:
            batch += 1
            show_batch(
                x,
                y,
                labels,
                batch_i=batch,
                preds=(
                    preds[(batch - 1) * 32 : 32 * batch] if preds is not None else None
                ),
                pcen=args.pcen,
            )
        break


import sys
from types import ModuleType, FunctionType
from gc import get_referents

# Custom objects know their class.
# Function objects seem to know way too much, including modules.
# Exclude modules as well.
BLACKLIST = type, ModuleType, FunctionType


def getsize(obj):
    """sum size of object & members."""
    if isinstance(obj, BLACKLIST):
        raise TypeError("getsize() does not take argument of type: " + str(type(obj)))
    seen_ids = set()
    size = 0
    objects = [obj]
    while objects:
        need_referents = []
        for obj in objects:
            if not isinstance(obj, BLACKLIST) and id(obj) not in seen_ids:
                seen_ids.add(id(obj))
                if isinstance(obj, np.ndarray):
                    size += obj.nbytes
                else:
                    size += sys.getsizeof(obj)
                need_referents.append(obj)
        objects = get_referents(*need_referents)
    return size * 0.000001


def show_batch(image_batch, label_batch, labels, batch_i=0, preds=None, pcen=False):
    recs = None
    tracks = None
    starts = None
    prob_thresh = 0.7
    if isinstance(label_batch, tuple):
        signal_batch = label_batch[2]
        recs = label_batch[3]
        tracks = label_batch[4]
        starts = label_batch[7]
        label_batch = label_batch[0]
        # print("IS t uple")
        # 1/0
    # min_freq = label_batch[3]
    # max_freq = label_batch[4]
    # recs = label_batch[3]
    # tracks = label_batch[4]
    # label_batch = label_batch[0]
    fig = plt.figure(figsize=(30, 30))
    plt.subplots_adjust(hspace=0.6)
    print("images in batch", len(image_batch), len(label_batch))
    num_images = len(image_batch)
    i = 0
    for n in range(num_images):
        predicted = ""

        if preds is not None:
            pred = preds[n]
            best_labels = np.argwhere(pred > prob_thresh).ravel()
            for lbl in best_labels:
                predicted = f"{predicted} {labels[lbl]}"
        # print("Y is ", label_batch[n])
        lbl = []
        for l_i, l in enumerate(label_batch[n]):
            if l > 0:
                lbl.append(labels[l_i])
        p = n
        ax = plt.subplot(num_images // 3 + 1, 3, p + 1)
        ax.get_xaxis().set_visible(False)

        i += 1
        # plot_spec(image_batch[n][:, :, 0], ax)
        # # plt.imshow(np.uint8(image_batch[n]))
        plot_title = f"{lbl}"
        if recs is not None:
            track = tracks[n].numpy().decode("utf8")
            rec = recs[n].numpy().decode("utf8")
            start_s = np.round(starts[n].numpy(), 1)
            signal_percent = np.round(signal_batch[n].numpy(), 1)
            plot_title = f"{plot_title} - {rec}:{track} at {start_s:.1f} sig {signal_percent:.1f}"
        plt.title(f"{plot_title}\n{predicted}")
        img = image_batch[n]
        if len(img.shape) == 1:
            # debug data is raw audio rather than a mel
            ax.specgram(img.numpy(), Fs=48000, NFFT=1024, noverlap=512)
        else:
            plot_mel(img[:, :, 0], ax, pcen=pcen)

        # plot_mel(image_batch[n][:, :, 0], ax)
        # np.save(f"dataset-images/batch-{batch_i}-{rec}-{start_s:.1f}.npy",image_batch[n])
    plt.savefig(f"dataset-images/batch-{batch_i}.png")
    # plt.show()


def plot_mfcc(mfccs, ax):
    img = librosa.display.specshow(mfccs.numpy(), x_axis="time", ax=ax)


def plot_mel(mel, ax, pcen=False):
    # mels are magnitude when using pcen otherwise power
    if pcen:
        mel_db = librosa.amplitude_to_db(mel.numpy(), ref=np.max)
    else:
        mel_db = librosa.power_to_db(mel.numpy(), ref=np.max)
    img = librosa.display.specshow(
        mel_db,
        x_axis="time",
        y_axis="mel",
        sr=48000,
        fmax=FMAX,
        fmin=FMIN,
        ax=ax,
        hop_length=HOP_LENGTH,
    )


def plot_spec(spec, ax):
    img = librosa.display.specshow(
        spec.numpy(), sr=48000, y_axis="log", x_axis="time", ax=ax
    )
    ax.set_title("Power spectrogram")
    # fig.colorbar(img, ax=ax, format="%+2.0f dB")


def plot_spectrogram(spectrogram, ax):
    spectrogram = spectrogram[:, :, 0]
    if len(spectrogram.shape) > 2:
        assert len(spectrogram.shape) == 3
        spectrogram = np.squeeze(spectrogram, axis=-1)
    # Convert the frequencies to log scale and transpose, so that the time is
    # represented on the x-axis (columns).
    # Add an epsilon to avoid taking a log of zero.
    log_spec = np.log(spectrogram.numpy().T + np.finfo(float).eps)
    height = log_spec.shape[0]
    width = log_spec.shape[1]
    X = np.linspace(0, np.size(spectrogram), num=width, dtype=int)
    Y = range(height)
    ax.pcolormesh(X, Y, log_spec)


def init_logging():
    """Set up logging for use by various classifier pipeline scripts.

    Logs will go to stderr.
    """

    fmt = "%(process)d %(thread)s:%(levelname)7s %(message)s"
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format=fmt, datefmt="%Y-%m-%d %H:%M:%S"
    )


# WEIGHT getting bird wrong less than getting specific specis wrong
# idea is  to insentivise learning specific birds
@tf.function
def weight_specific(x, y, num_labels, weighting, specific_mask, rest_weighting):
    # mask for all specifics
    specifics = tf.tensordot(y, specific_mask, 1)
    if specifics.shape == 0:
        return x, y
    specifics = tf.expand_dims(specifics, 1)
    bird_weighted = specifics * weighting
    rest = specifics - 1
    rest = tf.math.abs(rest)
    rest_weighting = tf.ones(num_labels)
    rest_weight = rest * rest_weighting
    mask = rest_weight + bird_weighted
    return x, y * mask


def get_weighting(dataset, labels):
    # weighting = {}
    # for i in range(len(labels)):
    #     if labels[i] in ["bird", "human"]:
    #         weighting[i] = 0.5
    #     elif labels[i] == "noise":
    #         weighting[i] = 0.9
    #     else:
    #         weighting[i] = 2
    # return weighting
    # excluded_labels = []
    dont_weigh = []
    # for l in labels:
    #     if l in ["human", "bird", "noise", "whistler", "morepork", "kiwi"]:
    #         continue
    #     dont_weigh.append(l)
    num_labels = len(labels)
    dist, _ = get_distribution(dataset, num_labels)
    for l, d in zip(labels, dist):
        print(l, "  : ", d)
    zeros = dist[dist == 0]
    non_zero_labels = num_labels - len(zeros)
    total = 0
    for d, l in zip(dist, labels):
        if l not in dont_weigh:
            total += d
    # total = np.sum(dist)
    weights = {}
    for i in range(num_labels):
        if labels[i] in dont_weigh:
            weights[i] = 1
        elif dist[i] == 0:
            weights[i] = 0
        else:
            weights[i] = (1 / dist[i]) * (total / non_zero_labels)
            # cap the weights
            weights[i] = min(weights[i], 4)
            weights[i] = max(weights[i], 0.25)
            # min(weight)
        print("WEights for ", labels[i], weights[i])
    return weights


from scipy.signal import butter, sosfilt, sosfreqz, freqs


# NOT USING AN OF THIS
def butter_bandpass(lowcut, highcut, fs, order=2):
    nyq = 0.5 * fs
    btype = "lowpass"
    freqs = []
    if lowcut > 0:
        btype = "bandpass"
        low = lowcut / nyq
        freqs.append(low)
    if highcut > 0:
        high = highcut / nyq
        if high < 1:
            freqs.append(high)
        else:
            btype = "highpass"
    else:
        btype = "highpass"
    if len(freqs) == 0:
        return None
    sos = butter(order, freqs, analog=False, btype=btype, output="sos")
    return sos


@tf.function
def butter_bitterns(mask, input, y):
    logging.info("Butter bitterns %s", mask)
    logging.info("Input is %s", input.shape)
    if tf.math.reduce_all(tf.math.equal(y[0], mask)):
        shape = input.shape
        input = butter_function(input, 100, 500, 10)
        input.set_shape(shape)

    logging.info("Input now is %s", input.shape)

    return input, y


@tf.function
def normalize_std(data):

    mean = tf.reduce_mean(data)
    stddev = tf.math.reduce_std(data)

    # Add a small epsilon to avoid division by zero
    stddev = stddev + tf.keras.backend.epsilon()

    # 2. Standardize the data
    return (data - mean) / stddev


# normalize between 0 and 1
@tf.function
def normalize_minmax(data):

    max_v = tf.reduce_max(data)
    min_v = tf.reduce_min(data)
    return 2 * ((data - min_v) / (max_v - min_v)) - 1


@tf.function
def normalize_acoustic_fixed(data):
    # Lock the boundaries to absolute decibel limits
    max_v = 0.0  # Because librosa.power_to_db(..., ref=np.max) caps peaks at 0
    min_v = -80.0  # Standard bioacoustic dynamic range floor

    # Clip the data first so any ultra-quiet outliers don't break the math
    data_clipped = tf.clip_by_value(data, min_v, max_v)

    # Scale exactly to the [-1, 1] range
    return 2 * ((data_clipped - min_v) / (max_v - min_v)) - 1


def power_to_root_compressed(mel):
    # Apply a fixed power-law compression (equivalent to BirdNET's initial state)
    # 0.25 (quad-root) or 0.33 (cube-root) squashes the dynamic range perfectly
    compressed_mel = tf.math.pow(mel, 0.25)
    return compressed_mel


# equipvalent of librosa.power_to_db
@tf.function
def power_to_db(mel):
    ref_v = tf.reduce_max(mel)
    amin = 1e-10
    mel = 10.0 * tf.keras.ops.log10(tf.math.maximum(amin, mel))
    mel -= 10.0 * tf.keras.ops.log10(tf.math.maximum(amin, ref_v))
    mel = tf.math.maximum(mel, tf.reduce_max(mel) - 80)
    return mel


@tf.function
def normalize(input, y):

    if isinstance(input, tuple):
        x = input[0]
        print("GOt tuple input")
    else:
        x = input
    # peak normalize to [-1, 1], keeping 0 as silence
    peak = tf.math.reduce_max(tf.math.abs(x), -1, keepdims=True)
    peak = tf.math.maximum(peak, 1e-6)
    x = tf.math.divide(x, peak)
    if isinstance(input, tuple):
        print("Returning tuple")
        return (x, input[1], input[2]), y
    else:
        return x, y


@tf.function
def raw_to_mel(x, y, pcen=False):
    """Raw audio batch to [batch, mels, time, 3].

    With pcen the mels are left as magnitude for the PCEN layer in the model,
    otherwise they are power, for the MagTransform layer in the model.
    """
    if isinstance(x, tuple):
        raw = x[0]
    else:
        raw = x

    stft = tf.signal.stft(
        raw,
        NFFT,
        HOP_LENGTH,
        fft_length=NFFT,
        window_fn=tf.signal.hann_window,
        pad_end=False,
        name=None,
    )
    stft = tf.transpose(stft, [0, 2, 1])
    stft = tf.math.abs(stft)
    if not pcen:
        # convert to power
        stft = tf.math.pow(stft, 2)
    batch_size = tf.keras.ops.shape(raw)[0]

    weights = tf.expand_dims(MEL_WEIGHTS, 0)
    weights = tf.repeat(weights, batch_size, 0)
    # [batch, mels, time] to match stored spectrograms
    image = tf.keras.backend.batch_dot(weights, stft)
    image = tf.expand_dims(image, axis=3)
    image = tf.repeat(image, 3, 3)

    if isinstance(x, tuple):
        x = (image, x[1], x[2])
    else:
        x = image
    return x, y


# AUGMENTATIONS


@tf.function
def tf_batch_mix_real_noise(
    bird_batch,
    noise_batch,
    label_batch,
    noise_class_id=0,
    max_noise_ratio=0.3,
    execution_probability=0.7,
):
    logging.error("IF USING tf_batch_mix_real_noise SHOULD ADD NOISE TO LABELS")
    raise Exception("IF USING tf_batch_mix_real_noise SHOULD ADD NOISE TO LABELS")
    """
    Blends real environmental noise clips into your primary batch,
    automatically bypassing files whose one-hot labels mark them as background noise.

    Parameters:
    - bird_batch (tf.Tensor): Target audio waveforms, shape [batch, time_samples].
    - noise_batch (tf.Tensor): Background noise clips to inject, shape [batch, time_samples].
    - label_batch (tf.Tensor): One-hot label matrix, shape [batch, num_classes].
    - noise_class_id (int): The column index representing the "Noise/Background" class.
    """
    shape_tensor = tf.shape(bird_batch)
    batch_size, time_samples = tf.split(shape_tensor, num_or_size_splits=2)
    batch_size = tf.squeeze(batch_size)
    # the last batch can be smaller than the noise batch
    noise_batch = noise_batch[:batch_size]

    # 1. Standard randomized probability mask for the batch items
    random_probs = tf.random.uniform(shape=[batch_size], minval=0.0, maxval=1.0)
    wants_noise_mask = tf.less(random_probs, execution_probability)

    # 2/3. Skip clips whose only label is noise (argmax would misfire on multi-label
    # rows, e.g. bird + noise)
    if isinstance(label_batch, (tuple, list)):
        # when loading all y (rec ids etc) the first element is the label
        label_batch = label_batch[0]
    label_batch = tf.cast(label_batch, tf.float32)
    noise_col = label_batch[:, noise_class_id]
    is_not_already_noise = tf.logical_not(
        tf.logical_and(
            noise_col > 0, tf.equal(tf.reduce_sum(label_batch, axis=-1), noise_col)
        )
    )

    # 4. Combine both conditions: Only mix if it rolls 'True' AND it isn't already a noise clip
    should_noise_mask = tf.logical_and(wants_noise_mask, is_not_already_noise)

    # 5. Determine unique scaling intensities per item
    noise_scales = tf.random.uniform(
        shape=[batch_size], minval=0.01, maxval=max_noise_ratio
    )
    final_scales = tf.where(should_noise_mask, noise_scales, tf.zeros([batch_size]))

    # 6. Broadcast scales across the time dimension and mix the signals
    expanded_scales = tf.expand_dims(final_scales, axis=-1)
    scaled_noise = tf.multiply(noise_batch, expanded_scales)
    mixed_batch = tf.add(bird_batch, scaled_noise)

    # maybe can just be clipped
    # 7. Rescale anything that went over 1.0 rather than hard clipping the peaks
    peaks = tf.reduce_max(tf.abs(mixed_batch), axis=-1, keepdims=True)
    output_batch = mixed_batch / tf.maximum(peaks, 1.0)

    return output_batch


@tf.function
def loud_level(
    audio, frame=2400, top_fraction=0.1, sr=SR, fmin=FMIN, fmax=FMAX, frame_step=2
):
    """[batch, samples] audio to [batch, 1] level of its loudest top_fraction of
    frame long frames (50 ms at 48 kHz), the level of the call rather than of
    the background between calls. Only energy between fmin and fmax (the mel
    range, what the model hears) counts, e.g. wind rumble below 100 Hz would
    otherwise make a clip seem louder than its bird. Every frame_step'th frame
    is measured, to halve the cost of the FFTs"""
    frames = tf.signal.frame(audio, frame, frame * frame_step)
    frames = frames * tf.signal.hann_window(frame)
    power = tf.square(tf.abs(tf.signal.rfft(frames)))
    freqs = np.fft.rfftfreq(frame, 1 / sr)
    band = tf.constant(((freqs >= fmin) & (freqs <= fmax)).astype(np.float32))
    energy = tf.reduce_sum(power * band, axis=-1)
    num_frames = (audio.shape[-1] - frame) // (frame * frame_step) + 1
    k = max(1, int(round(num_frames * top_fraction)))
    top, _ = tf.math.top_k(energy, k=k)
    return tf.sqrt(tf.reduce_mean(top, axis=-1, keepdims=True))


def apply_raw_mixup(
    bird_batch,
    noise_batch,
    alpha=0.2,
    bird_mix_prob=0.5,
    noise_mix_prob=0.7,
    animal_class_idx=-1,
    noise_class_idx=-1,
    mix_negatives=False,
    no_mix_idx=(),
    animal_noise_gain=None,
    mixup_mode="lam",
    mixup_db_range=(-12.0, 0.0),
    mixup_gain_range=(0.5, 0.7),
    mixup_max_gain=4.0,
    exclusive_noise=False,
):
    """
    Path 1 Optimized Mixup: 'bird_batch' now contains both Bird and Animal tracks.
    Bypasses Bird-to-Bird mixup for animal files to preserve pure animal training instances.

    mixup_mode "lam" blends the two clips lam * A + (1 - lam) * B and their
    labels the same way. "union" adds clip B at a random level in
    mixup_db_range dB relative to clip A (by rms) so it is always audible, and
    labels every bird in either clip 1, matching secondary labels. "peak"
    scales clip B so its peak is a random mixup_gain_range fraction of clip A's
    peak and labels every bird in either clip 1. Peaks follow the loudest
    call rather than the background, so B's noise isn't boosted the way rms
    levelling boosts a quiet noisy clip. "union-fixed" is union with each
    clip's level taken from its loudest frames (roughly the call rather than
    the background) and clip B's gain capped at mixup_max_gain
    """
    bird_audio_A, bird_label_A = bird_batch
    # noise dataset is wave only, labels are dropped in load_noise_dataset
    noise_audio = noise_batch

    # a pair is (label, per label sample weight), see get_a_dataset, anything
    # else after the label (e.g. debug's full y) is passed through
    weight_A = None
    extra_y = None
    if isinstance(bird_label_A, (tuple, list)):
        if len(bird_label_A) == 2:
            weight_A = tf.cast(bird_label_A[1], tf.float32)
        else:
            extra_y = tuple(bird_label_A[1:])
        bird_label_A = bird_label_A[0]

    bird_label_A = tf.cast(bird_label_A, tf.float32)

    batch_size = tf.shape(bird_audio_A)[0]
    noise_audio = noise_audio[:batch_size]

    # -------------------------------------------------------------
    # STEP 1: FAST GPU SHUFFLING VIA TF.ROLL
    # -------------------------------------------------------------
    bird_audio_B = tf.roll(bird_audio_A, shift=1, axis=0)
    bird_label_B = tf.roll(bird_label_A, shift=1, axis=0)

    # -------------------------------------------------------------
    # STEP 2: CONDITIONAL MIXUP (Bypassed if Stream A is an Animal)
    # -------------------------------------------------------------
    # Check if the current file in Stream A is an animal call
    if animal_class_idx >= 0:
        is_animal_A = tf.equal(bird_label_A[:, animal_class_idx], 1.0)
    else:
        # -1 would index the last label, so no animal label means nothing is an animal
        is_animal_A = tf.zeros([batch_size], dtype=tf.bool)

    random_bird_probs = tf.random.uniform(shape=[batch_size, 1], minval=0.0, maxval=1.0)

    # Condition: Only apply mixup if the random roll succeeds AND the file is NOT an animal
    mix_bird_mask = (random_bird_probs < bird_mix_prob) & tf.logical_not(
        tf.expand_dims(is_animal_A, -1)
    )
    if not mix_negatives:
        # clips with no label (noise only samples, untrained birds) stay
        # negatives, mixing a bird into them would make them bird samples and
        # leave few examples of nothing to detect. A noise label alone counts
        # as no label
        positive = bird_label_A
        if noise_class_idx >= 0:
            num_labels = bird_label_A.shape[-1] or tf.shape(bird_label_A)[-1]
            positive = positive * (1.0 - tf.one_hot(noise_class_idx, num_labels))
        has_label_A = tf.reduce_max(positive, axis=-1, keepdims=True) > 0
        mix_bird_mask = mix_bird_mask & has_label_A
    if no_mix_idx:
        # clips with these labels are never mixed, as clip A or clip B
        no_mix = (
            tf.reduce_max(
                tf.gather(bird_label_A, list(no_mix_idx), axis=1),
                axis=-1,
                keepdims=True,
            )
            > 0
        )
        no_mix = tf.logical_or(no_mix, tf.roll(no_mix, shift=1, axis=0))
        mix_bird_mask = mix_bird_mask & tf.logical_not(no_mix)
    mix_bird_mask_audio = tf.reshape(mix_bird_mask, [batch_size, -1])

    if mixup_mode == "union":
        rms_A = tf.sqrt(tf.reduce_mean(tf.square(bird_audio_A), axis=-1, keepdims=True))
        rms_B = tf.roll(rms_A, shift=1, axis=0)
        level_db = tf.random.uniform(
            [batch_size, 1], minval=mixup_db_range[0], maxval=mixup_db_range[1]
        )
        gain = rms_A / tf.maximum(rms_B, 1e-6) * tf.pow(10.0, level_db / 20.0)
        # a silent clip can't be set to a level relative to the other, so
        # those pairs aren't mixed rather than mislabelled
        has_sound = tf.logical_and(rms_A > 1e-5, rms_B > 1e-5)
        mix_bird_mask = tf.logical_and(mix_bird_mask, has_sound)
        mix_bird_mask_audio = tf.reshape(mix_bird_mask, [batch_size, -1])
        soft_mixed_audio = bird_audio_A + gain * bird_audio_B
        soft_mixed_labels = tf.maximum(bird_label_A, bird_label_B)
    elif mixup_mode == "union-fixed":
        loud_A = loud_level(bird_audio_A)
        loud_B = tf.roll(loud_A, shift=1, axis=0)
        level_db = tf.random.uniform(
            [batch_size, 1], minval=mixup_db_range[0], maxval=mixup_db_range[1]
        )
        gain = loud_A / tf.maximum(loud_B, 1e-6) * tf.pow(10.0, level_db / 20.0)
        # boosting a much quieter clip also boosts its background noise
        gain = tf.minimum(gain, mixup_max_gain)
        has_sound = tf.logical_and(loud_A > 1e-5, loud_B > 1e-5)
        mix_bird_mask = tf.logical_and(mix_bird_mask, has_sound)
        mix_bird_mask_audio = tf.reshape(mix_bird_mask, [batch_size, -1])
        soft_mixed_audio = bird_audio_A + gain * bird_audio_B
        soft_mixed_labels = tf.maximum(bird_label_A, bird_label_B)
    elif mixup_mode == "peak":
        peak_A = tf.reduce_max(tf.abs(bird_audio_A), axis=-1, keepdims=True)
        peak_B = tf.roll(peak_A, shift=1, axis=0)
        frac = tf.random.uniform(
            [batch_size, 1], minval=mixup_gain_range[0], maxval=mixup_gain_range[1]
        )
        # B's peak to frac of A's peak, the mix keeps A's level so the noise
        # overlay after this is as loud relative to A as without mixing
        gain = peak_A / tf.maximum(peak_B, 1e-6) * frac
        has_sound = tf.logical_and(peak_A > 1e-5, peak_B > 1e-5)
        mix_bird_mask = tf.logical_and(mix_bird_mask, has_sound)
        mix_bird_mask_audio = tf.reshape(mix_bird_mask, [batch_size, -1])
        soft_mixed_audio = bird_audio_A + gain * bird_audio_B
        soft_mixed_labels = tf.maximum(bird_label_A, bird_label_B)
    elif mixup_mode == "lam":
        # Sample standard MixUp lambdas (random gamma isn't supported by XLA,
        # so only sampled in this mode)
        gamma_1 = tf.random.gamma(shape=[batch_size, 1], alpha=alpha)
        gamma_2 = tf.random.gamma(shape=[batch_size, 1], alpha=alpha)
        lam = gamma_1 / (gamma_1 + gamma_2)
        lam_audio = tf.reshape(lam, [batch_size, -1])
        soft_mixed_audio = lam_audio * bird_audio_A + (1.0 - lam_audio) * bird_audio_B
        soft_mixed_labels = lam * bird_label_A + (1.0 - lam) * bird_label_B
    else:
        raise ValueError(f"Unknown mixup mode {mixup_mode}")

    # Route: Applies mixup to birds, keeps original pure tracks for animals
    mixed_bird_audio = tf.where(mix_bird_mask_audio, soft_mixed_audio, bird_audio_A)
    mixed_bird_labels = tf.where(mix_bird_mask, soft_mixed_labels, bird_label_A)
    if weight_A is not None:
        # a label left out of the loss in either clip is left out of the mix
        weight_B = tf.roll(weight_A, shift=1, axis=0)
        mixed_weights = tf.where(mix_bird_mask, weight_A * weight_B, weight_A)

    # -------------------------------------------------------------
    # STEP 3: BACKGROUND NOISE OVERLAY (Weather Injection only)
    # -------------------------------------------------------------
    random_noise_probs = tf.random.uniform(
        shape=[batch_size, 1], minval=0.0, maxval=1.0
    )
    mix_noise_mask = random_noise_probs < noise_mix_prob
    mix_noise_mask_audio = tf.reshape(mix_noise_mask, [batch_size, -1])

    # Keep noise strictly in the background (additive overlay)
    random_noise_gain = tf.random.uniform(
        shape=[batch_size, 1], minval=0.05, maxval=0.25
    )
    if animal_noise_gain is not None and animal_class_idx >= 0:
        # animal clips get no bird mixup, a wider range teaches them faint
        # e.g. a distant sheep with only its upper harmonics above the wind
        animal_gain = tf.random.uniform(
            shape=[batch_size, 1],
            minval=animal_noise_gain[0],
            maxval=animal_noise_gain[1],
        )
        random_noise_gain = tf.where(
            tf.expand_dims(is_animal_A, -1), animal_gain, random_noise_gain
        )
    scaled_noise = noise_audio * tf.reshape(random_noise_gain, [batch_size, -1])

    audio_with_noise = mixed_bird_audio + scaled_noise

    # Background weather injection leaves labels unchanged
    final_audio = tf.where(mix_noise_mask_audio, audio_with_noise, mixed_bird_audio)
    final_labels = mixed_bird_labels
    if exclusive_noise and noise_class_idx >= 0:
        # noise is only a label when nothing else is, e.g. a bird mixed with a
        # noise only clip is just the bird (also soft lam labels)
        num_labels = final_labels.shape[-1] or tf.shape(final_labels)[-1]
        not_noise = 1.0 - tf.one_hot(noise_class_idx, num_labels)
        has_other = tf.reduce_max(final_labels * not_noise, axis=-1, keepdims=True) > 0
        final_labels = tf.where(has_other, final_labels * not_noise, final_labels)

    # -------------------------------------------------------------
    # STEP 4: PEAK NORMALISATION
    # -------------------------------------------------------------
    peaks = tf.reduce_max(tf.abs(final_audio), axis=-1, keepdims=True)
    final_audio = final_audio / tf.maximum(peaks, 1e-6)

    if weight_A is not None:
        final_labels = (final_labels, mixed_weights)
    elif extra_y is not None:
        final_labels = (final_labels,) + extra_y
    return final_audio, final_labels


def selective_batch_mixup(audio_batch, label_batch, mixup_prob=0.7, alpha=0.4):
    """
    Applies mixup to a batch only a certain percentage of the time.
    """
    # 1. Roll a random number between 0.0 and 1.0 for the whole batch
    random_roll = tf.random.uniform(shape=[], minval=0.0, maxval=1.0)

    # when loading all y (rec ids etc) only the first element is the label to mix
    extra_y = None
    if isinstance(label_batch, (tuple, list)):
        extra_y = tuple(label_batch[1:])
        label_batch = label_batch[0]

    # 2. Define what happens if we DO mix up
    def apply_mixup():
        batch_size = tf.shape(audio_batch)[0]

        # Sample independent lambdas
        gamma_1 = tf.random.gamma(shape=[batch_size, 1], alpha=alpha)
        gamma_2 = tf.random.gamma(shape=[batch_size, 1], alpha=alpha)
        lam = gamma_1 / (gamma_1 + gamma_2)

        # Reshape for broadcasting
        lam_audio = tf.reshape(lam, [batch_size, -1])

        # Create pairs by rolling the batch
        audio_shuffled = tf.roll(audio_batch, shift=1, axis=0)
        label_shuffled = tf.roll(label_batch, shift=1, axis=0)

        # Mix and peak normalize audio
        mixed_audio = lam_audio * audio_batch + (1.0 - lam_audio) * audio_shuffled
        peaks = tf.reduce_max(tf.abs(mixed_audio), axis=-1, keepdims=True)
        mixed_audio = mixed_audio / tf.maximum(peaks, 1e-6)

        # Mix labels
        mixed_labels = lam * label_batch + (1.0 - lam) * label_shuffled
        return mixed_audio, mixed_labels

    def skip_mixup():
        return audio_batch, label_batch

    audio, label = tf.cond(random_roll < mixup_prob, apply_mixup, skip_mixup)
    if extra_y is not None:
        label = (label,) + extra_y
    return audio, label


@tf.function
def tf_batch_audio_roll(audio_batch, max_shift_pct=0.5, execution_probability=0.7):
    """
    Performs independent randomized circular audio rolls across a batch,
    but only applies it to a specific percentage of the items.

    Parameters:
    - audio_batch (tf.Tensor): Shape [batch_size, time_samples]
    - max_shift_pct (float): Max shift allowance as a fraction of audio length.
    - execution_probability (float): Probability (0.0 to 1.0) of applying the roll.
    """
    batch_size = tf.shape(audio_batch)[0]
    time_samples = tf.shape(audio_batch)[1]

    max_shift_samples = tf.cast(
        tf.cast(time_samples, tf.float32) * max_shift_pct, tf.int32
    )
    shift_amounts = tf.random.uniform(
        shape=[batch_size],
        minval=-max_shift_samples,
        maxval=max_shift_samples,
        dtype=tf.int32,
    )
    # items not chosen for the augmentation aren't shifted
    should_roll = tf.random.uniform(shape=[batch_size]) < execution_probability
    shift_amounts = tf.where(should_roll, shift_amounts, 0)

    # tf.roll per item is a circular copy, much cheaper than gathering through
    # a [batch, time] index table
    if audio_batch.shape[0] is not None:
        # fixed batch size (training drops the remainder)
        rolled = [
            tf.roll(audio, shift, axis=0)
            for audio, shift in zip(tf.unstack(audio_batch), tf.unstack(shift_amounts))
        ]
        return tf.stack(rolled)
    return tf.map_fn(
        lambda item: tf.roll(item[0], item[1], axis=0),
        (audio_batch, shift_amounts),
        fn_output_signature=audio_batch.dtype,
    )


@tf.function
def tf_batch_spec_augment(
    spectrogram_batch,
    max_freq_mask_pixels=8,
    max_time_mask_pixels=40,
    num_masks=2,
    execution_probability=0.8,
):
    """
    Applies SpecAugment (Frequency and Time Masking) to a batch of
    [batch, mels, time, channels] spectrograms.
    """
    tf.debugging.assert_rank(spectrogram_batch, 4)

    # Unpack dimensions dynamically without using any integer index brackets
    shape_tensor = tf.shape(spectrogram_batch)
    batch_size, freq_bins, time_steps, channels = tf.split(
        shape_tensor, num_or_size_splits=4
    )

    # Cast to scalar integers to drive random ranges and loop sizes safely
    batch_size = tf.squeeze(batch_size)
    freq_bins = tf.squeeze(freq_bins)
    time_steps = tf.squeeze(time_steps)

    # Decide which items in the batch get masked
    random_probs = tf.random.uniform(shape=[batch_size], minval=0.0, maxval=1.0)
    should_mask_mask = tf.less(random_probs, execution_probability)

    augmented_batch = tf.identity(spectrogram_batch)

    for _ in range(num_masks):
        # --- FREQUENCY BOUNDS ---
        freq_mask_heights = tf.random.uniform(
            shape=[batch_size], minval=0, maxval=max_freq_mask_pixels, dtype=tf.int32
        )
        freq_start_positions = tf.random.uniform(
            shape=[batch_size],
            minval=0,
            maxval=freq_bins - max_freq_mask_pixels,
            dtype=tf.int32,
        )

        # --- TIME BOUNDS ---
        time_mask_widths = tf.random.uniform(
            shape=[batch_size], minval=0, maxval=max_time_mask_pixels, dtype=tf.int32
        )
        time_start_positions = tf.random.uniform(
            shape=[batch_size],
            minval=0,
            maxval=time_steps - max_time_mask_pixels,
            dtype=tf.int32,
        )

        # --- COORDINATE GRIDS ---
        freq_indices = tf.expand_dims(
            tf.expand_dims(tf.expand_dims(tf.range(freq_bins), axis=0), axis=-1),
            axis=-1,
        )
        time_indices = tf.expand_dims(
            tf.expand_dims(tf.expand_dims(tf.range(time_steps), axis=0), axis=1),
            axis=-1,
        )

        f_start = tf.expand_dims(
            tf.expand_dims(tf.expand_dims(freq_start_positions, axis=-1), axis=-1),
            axis=-1,
        )
        f_end = f_start + tf.expand_dims(
            tf.expand_dims(tf.expand_dims(freq_mask_heights, axis=-1), axis=-1), axis=-1
        )

        t_start = tf.expand_dims(
            tf.expand_dims(tf.expand_dims(time_start_positions, axis=-1), axis=-1),
            axis=-1,
        )
        t_end = t_start + tf.expand_dims(
            tf.expand_dims(tf.expand_dims(time_mask_widths, axis=-1), axis=-1), axis=-1
        )

        # --- MASK LOGIC (Bracket-free boolean comparisons) ---
        is_freq_masked = tf.logical_and(
            tf.greater_equal(freq_indices, f_start), tf.less(freq_indices, f_end)
        )
        is_time_masked = tf.logical_and(
            tf.greater_equal(time_indices, t_start), tf.less(time_indices, t_end)
        )

        # --- COMBINE AND APPLY ---
        apply_mask_item = tf.expand_dims(
            tf.expand_dims(tf.expand_dims(should_mask_mask, axis=-1), axis=-1), axis=-1
        )
        final_mask = tf.logical_and(
            tf.logical_or(is_freq_masked, is_time_masked), apply_mask_item
        )

        augmented_batch = tf.where(
            final_mask, tf.zeros_like(augmented_batch), augmented_batch
        )

    return augmented_batch


# UNSUED


@tf.function
def butter_function(x, lowcut, highcut, order=2):
    x = tf.numpy_function(
        butter_bandpass_filter, [x, lowcut, highcut, 48000, order], tf.float32
    )
    return x


def butter_bandpass_filter(data, lowcut, highcut, fs=48000, order=2):
    if lowcut <= 0 and highcut <= 0:
        return data
    sos = butter_bandpass(lowcut, highcut, fs, order=order)
    if sos is None:
        return data
    filtered = sosfilt(sos, data)
    return np.float32(filtered)


def apply_pcen(x):
    x = librosa.pcen(x * (2**31), sr=48000, hop_length=281)
    return np.float32(x)


def pcen_function(x, y):
    x = tf.squeeze(x, 2)
    x = tf.numpy_function(apply_pcen, [x], tf.float32)

    x = tf.expand_dims(x, axis=2)
    return x, y


def filter_signal(x, y):
    return tf.math.greater(y[2], 0.0)
    # return tf.math.equal(tf.argmax(y[0]), 1)


# an attempt to filter out bad tracks by filtering out bird tracks
# that are predicted as noise or human
def filter_bad_tracks(x, y, labels):
    logging.info("Filtering bad tracks")
    # filtering before batching
    actual = y[0]
    # actual = tf.expand_dims(actual, 0)

    bad_preds = y[1]
    # bad_preds = tf.expand_dims(bad_preds, 0)
    # is bird
    num_labels = len(labels)
    bird_mask_2 = np.zeros(num_labels, dtype=bool)
    bird_mask_2[labels.index("bird")] = 1
    bird_mask_2 = tf.constant(bird_mask_2)
    label = tf.cast(actual, tf.bool)
    bird_l = tf.math.reduce_any(tf.math.logical_and(label, bird_mask_2))
    # , axis=1)

    noise_mask = np.zeros(num_labels, dtype=bool)
    bad_preds = tf.cast(bad_preds, tf.bool)
    # empty_l = tf.math.reduce_any(
    #     tf.math.logical_or(bad_preds, tf.constant(noise_mask)), axis=1
    # )
    # empty_l = tf.math.logical_not(empty_l)
    # dont filter on emtpy could be legit
    noise_mask[labels.index("noise")] = 1
    noise_mask[labels.index("human")] = 1

    # noise_mask[labels.index("human")] = 1

    noise_mask = tf.constant(noise_mask)
    # any that were predicted as noise or human
    pred_l = tf.math.reduce_any(tf.math.logical_and(bad_preds, noise_mask))  # , axis=1)

    # pred_l = tf.math.logical_or(pred_l, empty_l)
    pred_bird = tf.math.reduce_any(
        tf.math.logical_and(bad_preds, bird_mask_2)
    )  # , axis=1)

    # must be not bird and noise or human
    pred_bird = tf.logical_not(pred_bird)
    pred_l = tf.logical_and(pred_bird, pred_l)
    print(actual, " vs", bad_preds)
    print("leaves with following", tf.math.logical_and(bird_l, pred_l))
    # if a bird must have been predicted as a bird

    return tf.math.logical_and(bird_l, pred_l)


def filter_short(example):
    tfrecord_format = {"audio/raw_length": tf.io.FixedLenFeature((), tf.float32)}
    example = tf.io.parse_single_example(example, tfrecord_format)
    raw_length = tf.cast(example["audio/raw_length"], tf.float32)
    return raw_length != 2.0


if __name__ == "__main__":
    main()
