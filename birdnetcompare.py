import argparse
import csv
import json
import logging
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from utils import centre_bonus

# how close birdnet's guess is to the manual tag, best first
MATCH = "match"
RELATED = "related"
DIFFERENT = "different"
NO_BIRD = "no_bird"
NON_BIRD_TAG = "non_bird_tag"
STATUS_ORDER = [MATCH, RELATED, DIFFERENT, NO_BIRD]

# report sections, in output order
NO_TAGS_SECTION = "Tracks with no birdnet tags"
DIFFERING_SECTION = "Tracks with differing tags"
# birdnet found no bird in the track but there is a clear signal in the best
# rms window, so the manual tag is probably right and birdnet missed it
MISSED_SECTION = "Tracks with no birdnet tags but a clear signal"
MATCH_SECTION = "Tracks with matches"
NON_BIRD_SECTION = "Tracks with non bird tags"
SECTIONS = [
    NO_TAGS_SECTION,
    DIFFERING_SECTION,
    MISSED_SECTION,
    MATCH_SECTION,
    NON_BIRD_SECTION,
]

# signals starting below this many Hz are usually wind or handling noise, the
# default matches the lower edge of bird_rms in otherdata.py
SIGNAL_MIN_FREQ = 500
# species that call lower than that, by ebird code
SPECIES_SIGNAL_MIN_FREQ = {
    "ausbit1": 100,  # bittern
    "morepo2": 300,  # morepork
}

# seconds of audio birdnet gives each prediction
BIRDNET_WINDOW = 3

# manual tags that just mean "some bird"
GENERIC_BIRD_TAGS = {"bird", "unidentified", "other"}
# tags training uses that aren't ebird species, matched by an ebird code or by
# any birdnet species in the genus or family
GROUP_TAGS = {
    "rooster": {"code": "redjun"},
    "kiwi": {"genus": "Apteryx"},
    "dove": {"family": "Columbidae (Pigeons and Doves)"},
}
HUMAN_SCIENTIFIC = "Homo Sapiens"


def load_taxonomy(path):
    by_code = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            by_code[row["SPECIES_CODE"]] = {
                "code": row["SPECIES_CODE"],
                "category": row["CATEGORY"],
                "scientific": row["SCI_NAME"],
                "common": row["PRIMARY_COM_NAME"],
                "family": row["FAMILY"],
                "report_as": row["REPORT_AS"],
            }
    by_scientific = {}
    by_common = {}
    by_genus = {}
    for taxon in by_code.values():
        by_scientific.setdefault(taxon["scientific"].lower(), taxon)
        by_common.setdefault(label_key(taxon["common"]), taxon)
        if taxon["category"] == "species":
            by_genus.setdefault(genus(taxon).lower(), taxon)
    return by_code, by_scientific, by_common, by_genus


def label_key(name):
    return name.lower().replace(" ", "-").replace("'", "")


def species_taxon(taxon, by_code):
    # subspecies / forms report as their parent species
    while taxon["category"] != "species" and taxon["report_as"] in by_code:
        taxon = by_code[taxon["report_as"]]
    return taxon


@lru_cache(maxsize=None)
def training_maps():
    # imported when needed, utils reads classes.csv and the taxonomy from the
    # working dir and birdsconfig needs the repo dir
    from birdsconfig import RELABEL_MAP
    from utils import get_label_to_ebird_map

    return get_label_to_ebird_map(), RELABEL_MAP


def training_ebird_ids(what):
    """Ebird ids training gives a tag before and after birdsconfig RELABEL_MAP
    e.g. "kelp gull" -> gull, kelgul"""
    from utils import get_ebird_id

    ebird_map, relabel = training_maps()
    original = get_ebird_id(what, ebird_map)
    return relabel.get(original, original), original


def training_code(code):
    _, relabel = training_maps()
    return relabel.get(code, code)


def group_taxon(what, taxonomy):
    by_code, _, _, by_genus = taxonomy
    group = GROUP_TAGS.get(what)
    if group is None:
        return None
    if "code" in group:
        return by_code[group["code"]]
    family = group.get("family")
    if "genus" in group:
        family = by_genus[group["genus"].lower()]["family"]
    return {
        "code": what,
        "category": "group",
        "scientific": group.get("genus", ""),
        "common": what,
        "family": family,
        "report_as": "",
        "group_genus": group.get("genus"),
    }


def in_group(taxon, tag):
    # birdnet species is one of a group tag's species e.g. nibkiw1 for kiwi
    if tag.get("category") != "group":
        return False
    if tag["group_genus"] is not None:
        return genus(taxon) == tag["group_genus"]
    return taxon["family"] == tag["family"]


def tag_taxon(tag, taxonomy):
    by_code, _, by_common, _ = taxonomy
    taxon = by_code.get(tag.get("ebird_id"))
    if taxon is None:
        # relabelled ids aren't always ebird codes e.g. nibkiw1 -> kiwi
        for ebird_id in training_ebird_ids(tag["what"]):
            taxon = by_code.get(ebird_id)
            if taxon is not None:
                break
            taxon = group_taxon(ebird_id, taxonomy)
            if taxon is not None:
                return taxon
    if taxon is None:
        taxon = by_common.get(label_key(tag["what"]))
    return None if taxon is None else species_taxon(taxon, by_code)


def detection_taxon(detection, taxonomy):
    # birdnet 3.0 includes frogs, insects, mammals etc so only names in the
    # ebird taxonomy count as birds
    by_code, by_scientific, by_common, by_genus = taxonomy
    scientific = detection["scientific_name"]
    taxon = by_scientific.get(scientific.lower()) or by_common.get(
        label_key(detection["common_name"])
    )
    if taxon is not None:
        return species_taxon(taxon, by_code)
    # birdnet uses a few species names newer or older than this taxonomy, if the
    # genus is a bird genus treat it as its own bird species in that family
    relative = by_genus.get(scientific.split(" ")[0].lower())
    if relative is None:
        return None
    return {
        "code": scientific,
        "category": "species",
        "scientific": scientific,
        "common": detection["common_name"],
        "family": relative["family"],
        "report_as": "",
    }


def genus(taxon):
    return taxon["scientific"].split(" ")[0]


def same_species_renamed(a, b):
    # genus changes between taxonomy versions e.g. Charadrius -> Anarhynchus bicinctus
    epithet_a = a["scientific"].split(" ")[-1]
    epithet_b = b["scientific"].split(" ")[-1]
    return epithet_a == epithet_b and a["family"] == b["family"]


def compare(tag_taxa, generic_bird, bird_detections):
    if not bird_detections:
        return NO_BIRD, None
    if generic_bird and not tag_taxa:
        return MATCH, bird_detections[0]
    best = (DIFFERENT, None)
    for detection, taxon in bird_detections:
        for tag in tag_taxa:
            if (
                taxon["code"] == tag["code"]
                or same_species_renamed(taxon, tag)
                or in_group(taxon, tag)
            ):
                return MATCH, (detection, taxon)
            if genus(taxon) == genus(tag) or taxon["family"] == tag["family"]:
                if best[0] != RELATED:
                    best = (RELATED, (detection, taxon))
    return best


def best_rms(rms, segment_length=3, sr=48000, hop_length=281, centre_bonus=0):
    """First frame and rms sum of the segment_length window with the most rms,
    audiodataset uses this too. With centre_bonus a window centred on the rms
    (the track) has its sum scaled by 1 + centre_bonus, falling linearly to 1
    for windows at either end, so an off centre window has to be that much
    louder to win e.g. for tier1 where tracks are mostly centred on the call"""
    rms = np.asarray(rms, dtype=float)
    window_size = int(sr * segment_length / hop_length)
    if len(rms) <= window_size:
        return 0, float(rms.sum())
    # sums[i] is the window starting at frame i, the last one ends at the end
    sums = np.convolve(rms, np.ones(window_size), "valid")
    scores = sums
    if centre_bonus:
        # how far each window's centre is from the track centre, 0 when
        # centred and 1 at the first and last windows
        offsets = np.arange(len(sums))
        middle = (len(sums) - 1) / 2
        distance = np.abs(offsets - middle) / middle if middle else 0
        scores = sums * (1 + centre_bonus * (1 - distance))
    best = int(np.argmax(scores))
    return best, float(sums[best])


def rms_window(track, meta, bird_track, segment_length, centre_bonus=0):
    # loudest segment_length window of the track, rms starts at the track start
    rms = track.get("bird_rms" if bird_track else "noise_rms")
    if not rms:
        return None
    rms_hop = meta.get("rms_hop_length", 281)
    # rms is calculated on audio resampled to 48k
    rms_sr = meta.get("rms_sr", 48000)
    frame_length = rms_hop / rms_sr
    best_offset, _ = best_rms(
        np.array(rms), segment_length, rms_sr, rms_hop, centre_bonus
    )
    start = track.get("start", 0) + best_offset * frame_length
    end = min(start + segment_length, track.get("end", start))
    return start, end


def signal_cutoff(tag_taxa, generic_bird):
    if not tag_taxa and not generic_bird:
        # noise, human etc can be at any frequency
        return 0
    cutoffs = [
        SPECIES_SIGNAL_MIN_FREQ.get(t["code"], SIGNAL_MIN_FREQ) for t in tag_taxa
    ]
    if generic_bird:
        cutoffs.append(SIGNAL_MIN_FREQ)
    return min(cutoffs)


def track_signals(meta, start, end, min_freq):
    """Signals from identifytracks.signal_noise overlapping the track and
    starting at or above min_freq, strongest first. Each is
    [start, end, min_freq, max_freq] plus strength (mean db above background)
    from signal_version 1.1."""
    signals = meta.get("signal")
    if signals is None:
        return None
    found = [s for s in signals if s[0] < end and s[1] > start and s[2] >= min_freq]

    def strength(s):
        if len(s) > 4:
            return s[4]
        # older signals have no strength so use the box size
        return (s[1] - s[0]) * (s[3] - s[2])

    return sorted(found, key=lambda s: -strength(s))


def row_result(row):
    if row["status"] == MATCH:
        return MATCH_SECTION
    if row["status"] == NON_BIRD_TAG:
        return NON_BIRD_SECTION
    if row["status"] == NO_BIRD:
        if row["clear_signal"]:
            return MISSED_SECTION
        return NO_TAGS_SECTION
    return DIFFERING_SECTION


def clear_signal(signals, window, min_strength):
    """Strongest signal overlapping the best rms window, signals without a
    strength (signal_version 1.0) count if they overlap at all."""
    if not signals or window is None:
        return None
    for s in signals:
        if s[0] < window[1] and s[1] > window[0]:
            if len(s) <= 4 or s[4] >= min_strength:
                return s
    return None


def format_signals(signals):
    formatted = []
    for s in signals:
        text = f"{s[0]}-{s[1]}s {s[2]:.0f}-{s[3]:.0f}Hz"
        if len(s) > 4:
            text += f" {s[4]:.1f}dB"
        formatted.append(text)
    return "; ".join(formatted)


def overlapping(detections, start, end, tolerance):
    found = [
        d
        for d in detections
        if d["start"] < end + tolerance and d["end"] > start - tolerance
    ]
    # keep each species once at its highest confidence
    best_per_species = {}
    for d in sorted(found, key=lambda d: -d["confidence"]):
        best_per_species.setdefault(d["scientific_name"], d)
    return list(best_per_species.values())


def evaluate(found, tag_taxa, generic_bird, non_bird, taxonomy):
    bird_detections = []
    for d in found:
        taxon = detection_taxon(d, taxonomy)
        if taxon is not None:
            bird_detections.append((d, taxon))

    if tag_taxa or generic_bird:
        status, best = compare(tag_taxa, generic_bird, bird_detections)
    else:
        status, best = NON_BIRD_TAG, None
        human = [d for d in found if d["scientific_name"] == HUMAN_SCIENTIFIC]
        if "human" in non_bird and human:
            status, best = MATCH, (human[0], None)
    if best is None and bird_detections:
        best = bird_detections[0]
    return status, None if best is None else best[0], bird_detections


def model_code(code, relabel):
    code = training_code(code)
    return relabel.get(code, code)


def tag_codes(tag_taxa, manual, relabel):
    codes = {model_code(t["code"], relabel) for t in tag_taxa}
    for t in manual:
        codes.update(
            model_code(ebird_id, relabel) for ebird_id in training_ebird_ids(t["what"])
        )
    return codes


def tagged_as(taxon, code, tag_taxa, codes):
    return code in codes or any(
        same_species_renamed(taxon, t) or in_group(taxon, t) for t in tag_taxa
    )


def overlaps_track(start, end, other):
    # tracks next to each other e.g. 0-1 and 1-5 don't overlap
    return min(end, other["end"]) - max(start, other["start"]) > 0


def untagged_species(bird_detections, tag_taxa, manual, args, others=()):
    """Birdnet species in the track that aren't manually tagged, as {code:
    confidence}. Codes are relabelled as in training, and with relabel (from
    --labels-meta) merged into the model labels e.g. sbweye1 -> silver3.
    others are the tracks overlapping this one, a species tagged on one of them
    counts as tagged where the detection overlaps it"""
    min_conf = getattr(args, "untagged_min_conf", 0.5)
    relabel = getattr(args, "relabel", {})
    codes = tag_codes(tag_taxa, manual, relabel)
    other_codes = [(o, tag_codes(o["taxa"], o["manual"], relabel)) for o in others]
    untagged = {}
    for detection, taxon in bird_detections:
        if detection["confidence"] < min_conf:
            continue
        code = model_code(taxon["code"], relabel)
        if tagged_as(taxon, code, tag_taxa, codes):
            continue
        if any(
            overlaps_track(detection["start"], detection["end"], o)
            and tagged_as(taxon, code, o["taxa"], o_codes)
            for o, o_codes in other_codes
        ):
            continue
        untagged[code] = max(untagged.get(code, 0), detection["confidence"])
    return untagged


def format_untagged(untagged):
    ordered = sorted(untagged.items(), key=lambda kv: -kv[1])
    return "; ".join(f"{code}:{conf:.2f}" for code, conf in ordered)


def parse_untagged(text):
    return [item.rsplit(":", 1)[0] for item in text.split("; ") if item]


def format_detections(detections):
    return "; ".join(
        f"{d['common_name']}:{d['confidence']:.2f} ({d['start']}-{d['end']}s)"
        for d in detections
    )


# set on metadata whose "birdnet" is its tracks' results, see use_track_birdnet
TRACK_BIRDNET_KEY = "birdnet_from_tracks"


def use_track_birdnet(meta):
    """Makes meta["birdnet"] the results addtracks.py saved on its tracks, in
    windows lined up with each track, rather than birdnetanalyse.py's of the
    whole recording. The recording's are kept if it has them and a track has
    none. Returns "tracks", "recording" or None, which it has now"""
    tracks = meta.get("Tracks") or meta.get("tracks") or []
    results = [t["birdnet"] for t in tracks if t.get("birdnet") is not None]
    if results and (len(results) == len(tracks) or "birdnet" not in meta):
        meta["birdnet"] = [d for r in results for d in r]
        meta[TRACK_BIRDNET_KEY] = True
        return "tracks"
    return "recording" if "birdnet" in meta else None


def track_windows(start, end):
    """Back to back BIRDNET_WINDOW second windows from the track's start, one
    centred on a track that is shorter, as addtracks.py's are"""
    if end - start <= BIRDNET_WINDOW:
        first = max(0, (start + end - BIRDNET_WINDOW) / 2)
        return [(first, first + BIRDNET_WINDOW)]
    # small epsilon so float error doesn't add a window
    count = math.ceil((end - start) / BIRDNET_WINDOW - 1e-9)
    return [
        (start + i * BIRDNET_WINDOW, start + (i + 1) * BIRDNET_WINDOW)
        for i in range(count)
    ]


def birdnet_windows(start, end):
    """The birdnet windows a track covers, birdnet scores back to back
    BIRDNET_WINDOW second windows from the recording start so a 0-5s track has
    0-3 and 3-6"""
    # small epsilon so float error doesn't drop the window a track starts on
    first = math.floor(start / BIRDNET_WINDOW + 1e-9) * BIRDNET_WINDOW
    windows = []
    window_start = first
    while window_start < end:
        windows.append((window_start, window_start + BIRDNET_WINDOW))
        window_start += BIRDNET_WINDOW
    return windows


def window_result(
    filename,
    meta,
    track,
    primary,
    secondary,
    window,
    detections,
    tags,
    cutoff,
    others,
    taxonomy,
    args,
):
    """Comparison of one birdnet window of a track, to see which parts of a
    track birdnet finds the tag in e.g. to tighten tracks. tags are from the
    primary and secondary tags"""
    tag_taxa, generic_bird, non_bird = tags
    manual = primary + secondary
    if meta.get(TRACK_BIRDNET_KEY):
        # its windows overlap each other and may not line up with this one, only
        # use those covering at least half of it
        half = (window[1] - window[0]) / 2 - 1e-6
        detections = [
            d
            for d in detections
            if min(d["end"], window[1]) - max(d["start"], window[0]) >= half
        ]
    found = overlapping(detections, *window, 0)
    status, best, bird_detections = evaluate(
        found, tag_taxa, generic_bird, non_bird, taxonomy
    )
    signals = track_signals(meta, *window, cutoff)
    window_signal = clear_signal(signals, window, args.clear_signal_db)
    # birdnet doesn't find the track's tags but does find those of a track
    # overlapping the window, it may just be hearing the louder bird. Only for
    # reporting, the window still doesn't match
    overlap_match = status == DIFFERENT and any(
        overlaps_track(*window, o)
        and compare(o["taxa"], False, bird_detections)[0] == MATCH
        for o in others
    )
    return {
        "file": filename.name,
        "recording_id": meta.get("id"),
        "track_id": track.get("id"),
        "track_start": track.get("start", 0),
        "track_end": track.get("end", track.get("start", 0)),
        "manual_tags": ";".join(t["what"] for t in primary),
        "secondary_tags": ";".join(t["what"] for t in secondary),
        "window_start": window[0],
        "window_end": window[1],
        "status": status,
        "birdnet_tag": "" if best is None else best["common_name"],
        "birdnet_confidence": "" if best is None else best["confidence"],
        "signal_count": "" if signals is None else len(signals),
        "clear_signal": (
            "" if window_signal is None else format_signals([window_signal])
        ),
        "birdnet_birds": format_detections([d for d, _ in bird_detections]),
        "birdnet_untagged": format_untagged(
            untagged_species(bird_detections, tag_taxa, manual, args, others)
        ),
        "birdnet_overlap_match": overlap_match,
    }


def primary_tags(track):
    # manual tags that aren't secondary, the track's label
    return [
        t
        for t in track.get("tags", [])
        if t.get("automatic") is False and not t.get("secondary")
    ]


def secondary_tags(track):
    """The track's secondary tags, the same as audiodataset any tag marked
    secondary counts whether automatic or not. In tier1 the rarer of a clip's
    labels is made primary so these are as much the track's tags"""
    return [t for t in track.get("tags", []) if t.get("secondary")]


def is_bird_track(tags, taxonomy):
    return any(
        tag_taxon(t, taxonomy) is not None or t["what"] in GENERIC_BIRD_TAGS
        for t in tags
    )


def track_results(filename, meta, taxonomy, args, window_rows=None):
    """One comparison row per manually tagged track, and with window_rows (a
    list) a row per birdnet window of each track appended to it. Birdnet is
    compared with the track's primary and secondary tags"""
    detections = [d for d in meta["birdnet"] if d["confidence"] >= args.min_conf]
    tracks = [
        track
        for track in meta.get("Tracks", [])
        if any(t.get("automatic") is False for t in track.get("tags", []))
    ]
    if not tracks:
        return

    # every track's tags, birdnet species tagged on an overlapping track aren't
    # missing tags
    track_tags = []
    for track in tracks:
        manual = primary_tags(track) + secondary_tags(track)
        start = track.get("start", 0)
        track_tags.append(
            {
                "track": track,
                "start": start,
                "end": track.get("end", start),
                "manual": manual,
                "taxa": [
                    taxon
                    for taxon in (tag_taxon(t, taxonomy) for t in manual)
                    if taxon is not None
                ],
            }
        )

    for track in tracks:
        primary = primary_tags(track)
        secondary = secondary_tags(track)
        # birdnet finding any of them is a match
        manual = primary + secondary
        start = track.get("start", 0)
        end = track.get("end", start)
        others = [
            o
            for o in track_tags
            if o["track"] is not track and overlaps_track(start, end, o)
        ]

        tag_taxa = []
        generic_bird = False
        non_bird = []
        for tag in manual:
            taxon = tag_taxon(tag, taxonomy)
            if taxon is not None:
                tag_taxa.append(taxon)
            elif tag["what"] in GENERIC_BIRD_TAGS:
                generic_bird = True
            else:
                non_bird.append(tag["what"])

        # --window rms compares birdnet and looks for a clear signal in the best
        # rms window only, track uses start to end. Without it (build.py) birdnet
        # is compared over the track and the clear signal is from the rms window
        compare = getattr(args, "window", None)
        # bird_rms or noise_rms from the primary tags, as perchembed and
        # audiodataset do, so it is the same best window
        window = rms_window(
            track,
            meta,
            is_bird_track(primary, taxonomy),
            args.segment_length,
            centre_bonus(filename),
        )
        # args.segments, {track id: (start, end)}, compares just that part of
        # the track e.g. build.py --best-segment's best segment
        segment = (getattr(args, "segments", None) or {}).get(str(track.get("id")))
        if segment is not None:
            compare_window = segment
        elif compare == "rms" and window is not None:
            compare_window = window
        else:
            # tracks without rms data have no best window
            compare_window = (start, end)
        found = overlapping(detections, *compare_window, args.tolerance)
        status, best, bird_detections = evaluate(
            found, tag_taxa, generic_bird, non_bird, taxonomy
        )

        # same comparison using only the loudest window of the track
        rms_status, rms_best = "", None
        if window is not None:
            rms_found = overlapping(detections, *window, args.tolerance)
            rms_status, rms_best, _ = evaluate(
                rms_found, tag_taxa, generic_bird, non_bird, taxonomy
            )

        cutoff = signal_cutoff(tag_taxa, generic_bird)
        signals = track_signals(meta, start, end, cutoff)
        strongest = signals[0] if signals else None
        rms_signal = clear_signal(signals, window, args.clear_signal_db)
        track_signal = clear_signal(signals, (start, end), args.clear_signal_db)
        # which clear signal decides if a track birdnet heard nothing in was
        # missed by birdnet or is empty
        if segment is not None:
            used_signal = clear_signal(signals, segment, args.clear_signal_db)
        elif compare == "track":
            used_signal = track_signal
        else:
            used_signal = rms_signal

        if window_rows is not None:
            # args.windows, {track id: [(start, end)]}, checks just those parts
            # of each track e.g. where build.py's samples overlap it, tracks not
            # in it get no window rows
            given = getattr(args, "windows", None)
            if given is not None:
                windows = given.get(str(track.get("id")), [])
            # a given segment is the only window checked
            elif segment is not None:
                windows = [segment]
            elif meta.get(TRACK_BIRDNET_KEY):
                windows = track_windows(start, end)
            else:
                windows = birdnet_windows(start, end)
            for window_start, window_end in windows:
                window_rows.append(
                    window_result(
                        filename,
                        meta,
                        track,
                        primary,
                        secondary,
                        (window_start, window_end),
                        detections,
                        (tag_taxa, generic_bird, non_bird),
                        cutoff,
                        others,
                        taxonomy,
                        args,
                    )
                )

        yield {
            "file": filename.name,
            "recording_id": meta.get("id"),
            "track_id": track.get("id"),
            "start": start,
            "end": end,
            "rms_start": "" if window is None else round(window[0], 2),
            "rms_end": "" if window is None else round(window[1], 2),
            "manual_tags": ";".join(t["what"] for t in primary),
            "secondary_tags": ";".join(t["what"] for t in secondary),
            "manual_scientific": ";".join(t["scientific"] for t in tag_taxa),
            "status": status,
            "birdnet_tag": "" if best is None else best["common_name"],
            "birdnet_confidence": "" if best is None else best["confidence"],
            "birdnet_start": "" if best is None else best["start"],
            "birdnet_end": "" if best is None else best["end"],
            "rms_status": rms_status,
            "rms_birdnet_tag": "" if rms_best is None else rms_best["common_name"],
            "rms_birdnet_confidence": (
                "" if rms_best is None else rms_best["confidence"]
            ),
            "rms_birdnet_start": "" if rms_best is None else rms_best["start"],
            "rms_birdnet_end": "" if rms_best is None else rms_best["end"],
            "signal_cutoff": cutoff,
            "signal_count": "" if signals is None else len(signals),
            "signal_start": "" if strongest is None else strongest[0],
            "signal_end": "" if strongest is None else strongest[1],
            "signal_min_freq": "" if strongest is None else strongest[2],
            "signal_max_freq": "" if strongest is None else strongest[3],
            "signal_strength": (
                strongest[4] if strongest is not None and len(strongest) > 4 else ""
            ),
            "signals": "" if signals is None else format_signals(signals),
            "rms_clear_signal": (
                "" if rms_signal is None else format_signals([rms_signal])
            ),
            "track_clear_signal": (
                "" if track_signal is None else format_signals([track_signal])
            ),
            "clear_signal": (
                "" if used_signal is None else format_signals([used_signal])
            ),
            "birdnet_birds": format_detections([d for d, _ in bird_detections]),
            "birdnet_other": format_detections(
                [d for d in found if detection_taxon(d, taxonomy) is None]
            ),
            "birdnet_untagged": format_untagged(
                untagged_species(bird_detections, tag_taxa, manual, args, others)
            ),
            "birdnet_model": meta.get("birdnet_model"),
        }


def write_windows(path, window_rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(window_rows[0].keys()))
        writer.writeheader()
        writer.writerows(window_rows)
    logging.info("Wrote %s birdnet windows to %s", len(window_rows), path)

    # bird tracks birdnet finds the tag in, with windows at the start or end it
    # doesn't, those could be tightened to the windows with the tag
    by_track = {}
    for r in window_rows:
        by_track.setdefault((r["file"], r["track_id"]), []).append(r)
    found = (MATCH, RELATED)
    tightened = 0
    trimmed = 0.0
    for windows in by_track.values():
        hits = [i for i, w in enumerate(windows) if w["status"] in found]
        if not hits:
            continue
        first, last = hits[0], hits[-1]
        if first == 0 and last == len(windows) - 1:
            continue
        track_start, track_end = windows[0]["track_start"], windows[0]["track_end"]
        new_start = max(track_start, windows[first]["window_start"])
        new_end = min(track_end, windows[last]["window_end"])
        tightened += 1
        trimmed += (track_end - track_start) - (new_end - new_start)
    logging.info(
        "%s of %s tracks could be tightened to the birdnet windows with the tag, "
        "%.0fs trimmed in total",
        tightened,
        len(by_track),
        trimmed,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Compare manual track tags with birdnet detections"
    )
    parser.add_argument("dir", help="Directory to search for metadata .txt files")
    parser.add_argument("--out", default="birdnet-compare.csv")
    parser.add_argument(
        "--taxonomy",
        default=str(Path(__file__).parent / "eBird_taxonomy_v2024.csv"),
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.1,
        help="Ignore birdnet detections below this confidence",
    )
    parser.add_argument(
        "--segment-length",
        type=float,
        default=3,
        help="Length of the best rms window, birdnet uses 3s segments",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="Seconds of slack when overlapping detections with tracks",
    )
    parser.add_argument(
        "--clear-signal-db",
        type=float,
        default=12,
        help="Minimum signal strength (db above background) to count as a clear "
        "signal, signals have to be at least ~9.5db to be found at all",
    )
    parser.add_argument(
        "--untagged-min-conf",
        type=float,
        default=0.5,
        help="Minimum birdnet confidence for a species to be listed in "
        "birdnet_untagged, only detections above --min-conf are looked at",
    )
    parser.add_argument(
        "--labels-meta",
        help="Model metadata.txt, the untagged summary is limited to its labels "
        "and species are merged into them as in training",
    )
    parser.add_argument(
        "--window",
        choices=["rms", "track"],
        default="rms",
        help="Part of each track to compare with birdnet and look for a clear "
        "signal in, the best rms window or start to end",
    )
    parser.add_argument(
        "--windows-out",
        help="Also write a row per birdnet window (3s) of each track here e.g. a "
        "0-5s track has 0-3 and 3-6, to see where in a track birdnet finds the tag",
    )
    args = parser.parse_args()

    args.relabel = {}
    model_labels = None
    if args.labels_meta is not None:
        # birdsconfig needs the repo dir, only import it when it's wanted
        from birdsconfig import RELABEL_MAP

        args.relabel = RELABEL_MAP
        with open(args.labels_meta) as f:
            model_labels = set(json.load(f)["ebird_labels"])

    taxonomy = load_taxonomy(args.taxonomy)
    rows = []
    window_rows = [] if args.windows_out else None
    skipped = 0
    for txt in sorted(Path(args.dir).rglob("*.txt")):
        try:
            with open(txt) as f:
                meta = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(meta, dict) or "birdnet" not in meta:
            skipped += 1
            continue
        rows.extend(track_results(txt, meta, taxonomy, args, window_rows))

    if not rows:
        logging.info("No tracks with manual tags and birdnet results found")
        return

    if window_rows:
        write_windows(args.windows_out, window_rows)

    fieldnames = list(rows[0].keys())
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        for title in SECTIONS:
            section = [r for r in rows if row_result(r) == title]
            if not section and title == NON_BIRD_SECTION:
                continue
            section.sort(key=lambda r: (r["manual_tags"], r["file"], r["start"]))
            writer.writerow([f"{title} ({len(section)})"])
            writer.writerow(fieldnames)
            writer.writerows([r[k] for k in fieldnames] for r in section)
            writer.writerow([])

    counts = Counter(r["status"] for r in rows)
    rms_counts = Counter(r["rms_status"] for r in rows)
    logging.info("Wrote %s tracks to %s", len(rows), args.out)
    if skipped:
        logging.info("Skipped %s metadata files without birdnet results", skipped)
    for status in STATUS_ORDER + [NON_BIRD_TAG]:
        logging.info(
            "%s: %s (best rms window %s)",
            status,
            counts.get(status, 0),
            rms_counts.get(status, 0),
        )

    # tracks birdnet heard nothing in but which have a signal are the likely
    # birdnet misses, no signal either suggests an empty or wrong track
    no_bird = [r for r in rows if r["status"] == NO_BIRD and r["signal_count"] != ""]
    if no_bird:
        with_signal = sum(1 for r in no_bird if r["signal_count"] > 0)
        logging.info(
            "no_bird tracks with a signal: %s, without: %s",
            with_signal,
            len(no_bird) - with_signal,
        )
    missing_signal = sum(1 for r in rows if r["signal_count"] == "")
    if missing_signal:
        logging.info("No signal metadata for %s tracks", missing_signal)

    # per manual tag breakdown, worst performing tags are the interesting ones
    per_tag = {}
    for r in rows:
        for tag in r["manual_tags"].split(";"):
            per_tag.setdefault(tag, Counter())[r["status"]] += 1
    logging.info("Per tag (match / related / different / no_bird / total):")
    for tag, c in sorted(per_tag.items(), key=lambda kv: -sum(kv[1].values())):
        logging.info(
            "  %s: %s / %s / %s / %s / %s",
            tag,
            c[MATCH],
            c[RELATED],
            c[DIFFERENT],
            c[NO_BIRD],
            sum(c.values()),
        )

    # species birdnet hears in tracks that aren't tagged with them, likely
    # missing labels e.g. a blackbird calling behind a fantail
    untagged_per_tag = {}
    for r in rows:
        untagged = [
            code
            for code in parse_untagged(r["birdnet_untagged"])
            if model_labels is None or code in model_labels
        ]
        for tag in r["manual_tags"].split(";"):
            tag = training_ebird_ids(tag)[0]
            tag = args.relabel.get(tag, tag)
            counts = untagged_per_tag.setdefault(tag, [0, Counter()])
            counts[0] += 1
            counts[1].update(untagged)
    logging.info(
        "Untagged birdnet species per tag (conf >= %s), tag (tracks): species tracks",
        args.untagged_min_conf,
    )
    for tag, (total, c) in sorted(
        untagged_per_tag.items(), key=lambda kv: -sum(kv[1][1].values())
    ):
        if not c:
            continue
        logging.info(
            "  %s (%s tracks): %s",
            tag,
            total,
            ", ".join(f"{code} {count}" for code, count in c.most_common(8)),
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    main()
