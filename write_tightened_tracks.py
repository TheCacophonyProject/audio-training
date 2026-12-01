#!/usr/bin/env python3
"""Writes tighter tracks of the cacophony data into its metadata as a
"confirmed-tracks" list, by the rules of scripts/tighten_tracks.py, from a
perchembed --analyse flags csv (e.g. cacophony-flags-<model>.csv). "Tracks" is
left as is.

Each of a track's human tags is judged on its own, by the probe's score for that
tag (probe_scores), so a track tagged fantail and song thrush can keep fantail
and lose song thrush. Per recording and tag:
  - a track with fewer than --min-windows windows, a --keep-labels tag, a tag
    the probe has no class for or from a --trusted-devices recorder (default
    ninp12, whose tags are always right) keeps the tag over the whole track
  - a longer track keeps the tag only over its windows the probe scores the
    tag at least --min-prob, clipped to the track
  - the kept parts of the tag's tracks are merged where they overlap, so
    overlapping tracks of the same tag become one
A single window track keeps a tag unless the probe knows the tag well (out of
fold AP >= --single-window-min-ap, default 0.8, from the flags csv's trained on
windows) and scores it at most --single-window-max-prob (default 0.1). Tags
kept whole for other reasons (keep labels, trusted devices, no class) aren't
judged.

The kept parts of a track's tags that cover the same span become one confirmed
track with those tags, parts that differ become their own. A confirmed track
has the original's human primary tags that were kept (and tags that weren't
judged e.g. generic bird, no secondaries), with
  id            the original track's id, or <id>_1, <id>_2 ... when it
                becomes several tracks. A segment merging several tracks takes
                the id of the first of them (by start)
  source_track  that original track's id, merged_tracks all of them if more
  source        original (kept whole), tightened or both
  score         the best probe probability of the windows kept, if any
  minFreq / maxFreq of the tracks merged
  the original's rms data (upper_rms, bird_rms ...) over the segment, when it
                comes from one track, so the build still tightens it by rms
A track none of whose tags are kept has no confirmed track, it's dropped.
Tracks not in the flags csv (no human tag) are copied as they are.

    python3 write_tightened_tracks.py cacophony-flags-<model>.csv --dry-run

Generic bird is dropped from the labels, a track only tagged bird isn't judged
so is copied as it is (as when the flags csv leaves bird out).

--check-flags is a second probe's flags of the same windows, e.g. the main
from the combined probe and the check from the tier1 probe that never trained
on the cacophony data. It doesn't change what's written, the windows it
disagrees on go to --disagree-out:
  main_keeps_check_low    main >= --min-prob, check under --check-low
  main_drops_check_keeps  main under --min-prob, check >= it
Only windows that are judged (not kept whole) with a check score are compared.
"""

import argparse
import copy
import json
import logging
import multiprocessing
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

CONFIRMED_KEY = "confirmed-tracks"
COLUMNS = [
    "file",
    "recording_id",
    "track_id",
    "label",
    "track_start",
    "track_end",
    "window_start",
    "window_end",
    "probe_own_prob",
    "probe_scores",
]
# per frame rms over the track, sliced to a segment
RMS_LISTS = ["upper_rms", "noise_rms", "bird_rms", "track_rms"]
# kept as they are, they say how the rms was made
RMS_KEYS = [
    "upper_noise_bin",
    "lower_nose_bin",
    "bird_rms_bin",
    "track_rms_bin",
    "rms_hop_length",
    "rms_sr",
]


def merge(intervals):
    """Merges overlapping (start, end) intervals, as tighten_tracks.py"""
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def single_window_dropped(tag, prob, args):
    """A single window track's tag the probe knows well (out of fold AP at least
    --single-window-min-ap) that it scores at most --single-window-max-prob"""
    if args.single_window_max_prob is None or prob is None or prob != prob:
        return False
    return (
        args.label_ap.get(tag, 0.0) >= args.single_window_min_ap
        and prob <= args.single_window_max_prob
    )


def segments(rows, args, tag=""):
    """[(start, end, sources, score, track ids)] of one recording tag's
    windows by the tighten_tracks.py rules, rows are (track id, start, end,
    window start, window end, the probe's score for the tag, keep whole)"""
    by_track = defaultdict(list)
    for r in rows:
        by_track[r[0]].append(r)
    intervals = []
    for track_id, windows in by_track.items():
        _, start, end, *_rest = windows[0]
        if len(windows) < args.min_windows or windows[0][6]:
            # a short track is kept whole, unless the probe is sure it's wrong
            # (kept whole for other reasons, e.g. a trusted device, it isn't
            # judged)
            if (
                not windows[0][6]
                and len(windows) == 1
                and single_window_dropped(tag, windows[0][5], args)
            ):
                continue
            intervals.append((start, end, "original", None, track_id))
            continue
        for _, start, end, w_start, w_end, prob, _ in windows:
            if prob >= args.min_prob:
                intervals.append(
                    (max(w_start, start), min(w_end, end), "tightened", prob, track_id)
                )
    out = []
    for s, e in merge((i[0], i[1]) for i in intervals):
        # zero length tracks are kept too, so <= at the edges
        inside = [i for i in intervals if i[0] <= e and i[1] >= s]
        probs = [i[3] for i in inside if i[3] is not None]
        out.append(
            (
                s,
                e,
                ";".join(sorted({i[2] for i in inside})),
                max(probs) if probs else None,
                list(dict.fromkeys(i[4] for i in sorted(inside))),
            )
        )
    return out


def slice_rms(original, start, end):
    """The original track's rms data over start - end, None if it has none.
    Rms frames start at the track start"""
    if "upper_rms" not in original:
        return None
    hop = original.get("rms_hop_length", 281)
    sr = original.get("rms_sr", 48000)
    frame = hop / sr
    first = max(0, int(round((start - float(original["start"])) / frame)))
    last = first + int(round((end - start) / frame)) + 1
    rms = {k: original[k] for k in RMS_KEYS if k in original}
    for k in RMS_LISTS:
        if k in original:
            rms[k] = original[k][first:last]
    return rms


_EBIRD_MAP = None


def to_label(what):
    """A tag's what as the flags csv's labels, ebird id then RELABEL_MAP"""
    global _EBIRD_MAP
    from birdsconfig import RELABEL_MAP
    from utils import get_ebird_id, get_label_to_ebird_map

    if _EBIRD_MAP is None:
        _EBIRD_MAP = get_label_to_ebird_map()
    ebird_id = get_ebird_id(what, _EBIRD_MAP)
    return RELABEL_MAP.get(ebird_id, ebird_id)


def write_file(job):
    txt, tag_rows, args = job
    counts = Counter()
    try:
        with open(txt) as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logging.warning("Can't read %s %s", txt, e)
        counts["unreadable"] += 1
        return counts
    originals = {str(t.get("id")): t for t in meta.get("Tracks") or []}
    # owner track id -> its segments, (start, end, source, score, track ids, tag)
    owned = defaultdict(list)
    # track id -> the tags judged on it
    judged = defaultdict(set)
    for tag, rows in tag_rows.items():
        for r in rows:
            judged[str(r[0])].add(tag)
        found = segments(rows, args, tag)
        if not found:
            counts["tags dropped from a recording, nothing kept"] += 1
        for s, e, source, score, track_ids in found:
            owner = str(track_ids[0])
            owned[owner].append((s, e, source, score, [str(t) for t in track_ids], tag))
            counts[f"segments {source}"] += 1

    confirmed = []
    for original in meta.get("Tracks") or []:
        track_id = str(original.get("id"))
        if track_id not in judged:
            # no human tag, not judged
            confirmed.append(copy.deepcopy(original))
            counts["tracks not scored, copied"] += 1
            continue
        # a track's tags kept over the same span share a confirmed track
        spans = {}
        for s, e, source, score, track_ids, tag in owned.get(track_id, []):
            span = spans.setdefault(
                (round(float(s), 4), round(float(e), 4)),
                {"tags": set(), "sources": set(), "scores": [], "track_ids": []},
            )
            span["tags"].add(tag)
            span["sources"].update(source.split(";"))
            if score is not None:
                span["scores"].append(score)
            for t in track_ids:
                if t not in span["track_ids"]:
                    span["track_ids"].append(t)
        if not spans:
            counts["tracks dropped or merged into another"] += 1
            continue
        kept_tags = set().union(*(sp["tags"] for sp in spans.values()))
        lost = judged[track_id] - kept_tags
        if lost:
            counts["tags dropped from a kept track"] += len(lost)
        if len(spans) > 1:
            counts["tracks split"] += 1
        human = [
            t
            for t in original.get("tags", [])
            if t.get("automatic") is False and not t.get("secondary") and t.get("what")
        ]
        for i, ((s, e), span) in enumerate(sorted(spans.items())):
            # the span's kept tags, and tags that weren't judged (e.g. bird)
            tags = [
                copy.deepcopy(t)
                for t in human
                if to_label(t["what"]) in span["tags"]
                or to_label(t["what"]) not in judged[track_id]
            ]
            track = {
                "id": original.get("id") if len(spans) == 1 else f"{track_id}_{i + 1}",
                "start": s,
                "end": e,
                "tags": tags,
                "source_track": original.get("id"),
                "source": ";".join(sorted(span["sources"])),
            }
            track_ids = span["track_ids"]
            if len(track_ids) > 1:
                track["merged_tracks"] = [originals[t].get("id") for t in track_ids]
                counts["segments merging tracks"] += 1
            if span["scores"]:
                track["score"] = round(float(max(span["scores"])), 3)
            merged = [originals[t] for t in track_ids if t in originals]
            for k, pick in (("minFreq", min), ("maxFreq", max)):
                values = [m.get(k) for m in merged]
                if values and all(v is not None for v in values):
                    track[k] = pick(float(v) for v in values)
            if len(merged) == 1:
                rms = slice_rms(original, track["start"], track["end"])
                if rms is not None:
                    track.update(rms)
            confirmed.append(track)
    meta.pop("filtered-tracks", None)
    meta[CONFIRMED_KEY] = confirmed
    counts["confirmed tracks"] += len(confirmed)
    if not args.dry_run:
        from addtracks import write_meta

        write_meta(Path(txt), meta)
    counts["files"] += 1
    return counts


def label_ap(flags):
    """The probe's out of fold average precision per label, over the windows it
    trained on (trained_on, train_label from perchembed --analyse)"""
    from sklearn.metrics import average_precision_score

    columns = ["trained_on", "train_label", "probe_scores"]
    parts = []
    for chunk in pd.read_csv(flags, usecols=lambda c: c in columns, chunksize=200000):
        if not set(columns) <= set(chunk.columns):
            raise ValueError(
                f"{flags} has no {columns} columns, remake it with the current "
                "perchembed.py or pass --single-window-max-prob -1"
            )
        parts.append(chunk[chunk.trained_on.astype(str) == "True"])
    d = pd.concat(parts)
    if d.empty:
        return {}
    scores = d.probe_scores.str.split(";")
    classes = [x.rsplit(":", 1)[0] for x in scores.iloc[0]]
    probs = np.array([[float(x.rsplit(":", 1)[1]) for x in row] for row in scores])
    truth = d.train_label.fillna("").str.split(";").apply(set)
    ap = {}
    for j, c in enumerate(classes):
        y = truth.apply(lambda t: c in t).to_numpy()
        if y.any():
            ap[c] = float(average_precision_score(y, probs[:, j]))
    return ap


def compare_check(args, d):
    """Logs and writes the judged windows the check probe disagrees on"""
    key = ["file", "track_id", "window_start"]
    check = pd.read_csv(
        args.check_flags, usecols=key + ["probe_own_prob"], low_memory=False
    ).rename(columns={"probe_own_prob": "check_prob"})
    # one row per window, its min own prob as before, the tag rows repeat it
    judged = d[~d.keep_whole].drop_duplicates(key).drop(columns=["tag", "tag_prob"]).copy()
    for frame in (judged, check):
        frame["track_id"] = frame["track_id"].astype(str)
    m = judged.merge(check, on=key, how="left")
    m = m[m.check_prob.notna()]
    m["check"] = "agree"
    m.loc[(m.probe_own_prob >= args.min_prob) & (m.check_prob < args.check_low), "check"] = (
        "main_keeps_check_low"
    )
    m.loc[(m.probe_own_prob < args.min_prob) & (m.check_prob >= args.min_prob), "check"] = (
        "main_drops_check_keeps"
    )
    logging.info(
        "Check probe %s on %s judged windows: %s",
        args.check_flags,
        len(m),
        m.check.value_counts().to_dict(),
    )
    disagree = m[m.check != "agree"]
    if len(disagree):
        logging.info(
            "Disagreements per label:\n%s",
            disagree.groupby(["label", "check"]).size().unstack(fill_value=0).to_string(),
        )
    if args.disagree_out:
        disagree.drop(columns=["keep_whole"]).to_csv(args.disagree_out, index=False)
        logging.info("Wrote %s disagreements to %s", len(disagree), args.disagree_out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("flags", help="perchembed --analyse flags csv")
    parser.add_argument("--labels", nargs="+", help="Only these labels, default all")
    parser.add_argument(
        "--keep-labels",
        nargs="+",
        default=["comred", "nezpig2"],
        help="Tracks with any of these labels are kept whole",
    )
    parser.add_argument(
        "--single-window-max-prob",
        type=float,
        default=0.1,
        help="A single window track (kept whole otherwise) is dropped if the "
        "probe scores its label at most this and knows the label well "
        "(--single-window-min-ap), a negative value never drops them",
    )
    parser.add_argument(
        "--single-window-min-ap",
        type=float,
        default=0.8,
        help="The probe's out of fold average precision a label needs, from the "
        "flags csv's trained on windows, for its single window tracks to be judged",
    )
    parser.add_argument(
        "--trusted-devices",
        nargs="*",
        default=["ninp12"],
        help="Device names (the last part of the recording's file name, e.g. "
        "1612615-20221005-114844-ninp12) whose tags are always trusted, their "
        "tracks are kept whole and never compared",
    )
    parser.add_argument("--min-prob", type=float, default=0.4)
    parser.add_argument(
        "--min-windows",
        type=int,
        default=2,
        help="Only tighten tracks with at least this many windows, shorter are "
        "kept whole",
    )
    parser.add_argument(
        "--check-flags",
        help="Another probe's flags of the same windows, only compared, see the top",
    )
    parser.add_argument("--disagree-out", help="Windows the check probe disagrees on")
    parser.add_argument("--check-low", type=float, default=0.1)
    parser.add_argument("--dry-run", action="store_true", help="Count, don't write")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.single_window_max_prob is not None and args.single_window_max_prob < 0:
        args.single_window_max_prob = None
    args.label_ap = {}
    if args.single_window_max_prob is not None:
        args.label_ap = label_ap(args.flags)
        known = sorted(l for l, ap in args.label_ap.items() if ap >= args.single_window_min_ap)
        logging.info(
            "Single window tracks of %s labels with out of fold AP >= %s are "
            "judged, dropped if the probe scores them <= %s: %s",
            len(known),
            args.single_window_min_ap,
            args.single_window_max_prob,
            known,
        )
    d = pd.read_csv(args.flags, usecols=COLUMNS, low_memory=False)
    d = d[d.label.notna()]
    # generic bird says nothing about the species, a track only tagged bird
    # isn't judged (copied as it is)
    tags = d.label.str.split(";").apply(lambda t: sorted(set(t) - {"bird", ""}))
    d = d[tags.apply(bool)].assign(
        label=tags[tags.apply(bool)].apply(";".join), tag=tags[tags.apply(bool)]
    )
    # a row per window and tag, with the probe's score for that tag
    d = d.explode("tag")
    if args.labels:
        d = d[d.tag.isin(args.labels)]

    def tag_prob(scores, tag):
        if not isinstance(scores, str):
            return np.nan
        for item in scores.split(";"):
            label, _, value = item.rpartition(":")
            if label == tag:
                return float(value)
        return np.nan

    d["tag_prob"] = [tag_prob(sc, t) for sc, t in zip(d.probe_scores, d.tag)]
    d = d.drop(columns=["probe_scores"])
    trusted = d.file.map(lambda f: Path(f).stem.rsplit("-", 1)[-1]).isin(
        set(args.trusted_devices or [])
    )
    if trusted.any():
        logging.info(
            "%s windows of %s recordings from trusted devices %s, kept whole",
            d[trusted].drop_duplicates(["file", "track_id", "window_start"]).shape[0],
            d[trusted].file.nunique(),
            args.trusted_devices,
        )
    d = d.assign(
        keep_whole=d.tag.isin(args.keep_labels) | trusted | d.tag_prob.isna()
    )
    if args.single_window_max_prob is not None:
        windows = d.groupby(["file", "track_id", "tag"]).tag.transform("size")
        single = d[(windows == 1) & ~d.keep_whole]
        dropped = single[
            [single_window_dropped(t, p, args) for t, p in zip(single.tag, single.tag_prob)]
        ]
        # a track losing every tag is dropped, others keep the rest
        tracks = single.groupby(["file", "track_id"]).tag.size()
        lost = dropped.groupby(["file", "track_id"]).tag.size()
        whole = int((lost == tracks.reindex(lost.index)).sum())
        logging.info(
            "Single window tracks: %s tags of %s judged dropped (%s tracks lose "
            "every tag, %s keep their other tags), per tag %s",
            len(dropped),
            len(single),
            whole,
            len(lost) - whole,
            dropped.tag.value_counts().to_dict(),
        )
    if args.check_flags:
        compare_check(args, d)

    jobs = []
    for txt, g in d.groupby("file"):
        tag_rows = {
            tag: list(
                zip(
                    tg.track_id,
                    tg.track_start,
                    tg.track_end,
                    tg.window_start,
                    tg.window_end,
                    tg.tag_prob,
                    tg.keep_whole,
                )
            )
            for tag, tg in g.groupby("tag")
        }
        jobs.append((txt, tag_rows, args))
    logging.info(
        "%s %s window tags of %s files%s",
        "Checking" if args.dry_run else "Writing",
        len(d),
        len(jobs),
        ", dry run" if args.dry_run else "",
    )
    total = Counter()
    with multiprocessing.Pool(args.workers) as pool:
        for i, counts in enumerate(pool.imap_unordered(write_file, jobs, chunksize=32)):
            total.update(counts)
            if i % 2000 == 0:
                logging.info("%s / %s files", i, len(jobs))
    for k, v in sorted(total.items()):
        logging.info("  %s: %s", k, v)


if __name__ == "__main__":
    main()
