"""Tag recordings from their BirdNET and cacophony model predictions (added by
addtracks.py): downloaded xeno-canto recordings by their folder's bird, or with
--agreed-windows any recordings (e.g. our own) by the birds both models agree
on. Every tag and track it makes has "source": "auto_tagger" and "automatic":
false, build.py --auto-tags decides whether they are used.

--agreed-windows: for each BirdNET window (3s) of a track with no human tag
where BirdNET (>= --birdnet-threshold) and the model (a window overlapping at
least half of it scoring >= the label's threshold) find the same bird, a new
track of exactly that window is made with those birds, and any other bird
BirdNET finds in the window (>= --secondary-threshold) as secondary. Birds in
BIRDNET_ONLY need only BirdNET while the model has no label for them. The
recording's own tracks are left as they are, as are tracks with a human tag.
Folders are searched recursively.

--hinted: for each track people tagged (e.g. tier1's 5s clips, with secondary
birds) the birds they tagged are the hints. Each is put on the window it is most
likely in: BirdNET's highest scoring window of it (through BIRDNET_ALIASES too),
or if BirdNET never finds it the model's highest scoring window. Birds sharing a
window share a track, so a clip gets one track if its secondaries are in the
primary's window, more if not (ids <track>_hint0 for the primary's, _hint1 ...).
Placed birds' tags are "confirmed": true, labels of the window. Birds neither
places go on the primary's track as "confirmed": false (and "secondary"),
build.py makes them soft labels (weight 0), never labels. A track
whose primary isn't placed gets none. The track the hints came from gets "source":
--original-source (tier1), for build.py --skip-track-sources tier1 --auto-tags only.
Run addtracks.py --birdnet-overlap 2 on them first for BirdNET windows 1s apart.
Birds in PROBE_FALLBACK that BirdNET and the model don't find are put on the
probe's window of them instead, from the clip's "confirmed-tracks"
(write_best_windows.py), "from": "probe".

BirdNET birds the geo model doesn't expect where and when a recording was made
(the eBird codes addtracks.py saves in birdnet_geo) are ignored, except a
xeno-canto recording's own bird. Recordings with no saved geo list aren't
filtered, --no-geo turns it off.

Otherwise each folder's name is the label its recordings are for, e.g. xenocanto/yellow2.
A track is tagged with that label when BirdNET or the model finds it:

  BirdNET  a detection on the track >= --birdnet-threshold whose species maps to
           the label (or is the recording's own xeno-canto species, so sheep and
           goat folders work too)
  model    the label's maximum over the track's windows >= its threshold (from
           --thresholds, else --default-threshold), sheep and goat use "animal"

Tracks where neither finds it get no tags, unless --both-tags: then they are
tagged with any other bird BirdNET and the model both find on them. These
are a track's main tags. On a track with main tags any other bird BirdNET finds
is tagged too with "secondary": true, the model alone only adds secondaries
with --model-secondary (it calls overseas birds our labels, e.g. every
yellowhammer track eurbla at ~0.78). A secondary only one of them finds is
"confirmed": false, build.py makes it a soft label (weight 0), one both find is a
label. Each tag says where it came from, "from":
birdnet, cacophony or both, and "model_has_label" whether the model has the
label so could have found it too (left out if the recording has no model
scores). build.py --tag-from both uses it. Tags this script added before (those with "from")
are replaced, other tags are kept.

A secondary bird is often in only part of a track, so tagging the whole track
labels audio it isn't in. --window-tracks instead puts each secondary BirdNET
finds on a new track of exactly the BirdNET window (3s) it was found in, with
the track's main tags that were found in that window: by BirdNET in it, or by
the model in a window overlapping at least half of it. If none were, the birds
both models find in the window are its main tags instead ("generated_by": "auto_tagger", "source_track"
the track it came from, its BirdNET results and its rms data for the window).
The window is the audio BirdNET judged, so a sample of it has the bird.
A related species BirdNET gives for one of our birds (BIRDNET_ALIASES) counts as
our bird if it's the folder's, or if the model finds ours in the same window and
the recording is from Australasia.
--shrink-tracks shortens a track with main tags to the windows (BirdNET's or the
model's) its main tags were found in, keeping its times in original_start and
original_end, e.g. a 10-16s track whose bird is only found at 10-13s becomes
10-13s. Its rms data still starts at original_start.

Every run first removes the tracks it made before and gives shrunk tracks their
original times back, so it can be re-run with other settings.

python3 scripts/auto_tagger.py /data/audio-data/xenocanto/* \\
    --thresholds ~/cacophony/classifier-data/audio-training/spect/v14/spectv14Cap5000/confusion-val_loss-thresholds-matches.npz \\
    --both-tags --window-tracks --shrink-tracks
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from summit_night_calls import NOT_BIRDS  # noqa: E402
from cap_birdnet_csv import load_thresholds, max_scores  # noqa: E402
import birdnetcompare as bc  # noqa: E402

# folders whose label the model only has as a group
MODEL_LABEL = {"sheep": "animal", "goat": "animal"}
# a window track gets a main tag the model found in a window overlapping at
# least this fraction of it, the model's windows don't line up with BirdNET's
MIN_MODEL_OVERLAP = 0.5
# BirdNET calls these birds of ours a related species, in --agreed-windows its
# detection agrees with the model when the model has our label in that window
BIRDNET_ALIASES = {
    "grebit1": "ausbit1",  # Eurasian Bittern, booms like ours
    "manwhi1": "y01193",  # Mangrove Whistler, a Pachycephala on Norfolk
    "wilplo": "rebdot1",  # Wilson's Plover, a Charadrius like our dotterels
    "whtfan1": "nezfan1",  # White-throated Fantail
    "gryger1": "noiger1",  # Gray Gerygone, only on Norfolk (NORFOLK_ONLY)
    # not in NZ. Ours (varoys1, soioys1) are merged into oyster1 by RELABEL_MAP
    "euroys1": "oyster1",  # Eurasian Oystercatcher
    # overseas pipits, ours is the only one in NZ
    "trepip": "auspip3",  # Tree Pipit
    "meapip1": "auspip3",  # Meadow Pipit
    "tawpip1": "auspip3",  # Tawny Pipit
}
# gryger1 is our grey warbler too, which isn't on Norfolk: there BirdNET's
# gryger1 is only ever the alias, elsewhere never
NORFOLK_ONLY = {"gryger1"}
# Norfolk Island and Phillip Island
NORFOLK = {"lat": (-29.2, -28.9), "lng": (167.8, 168.1)}
# --hinted: labels put on the probe's window (confirmed-tracks) when neither
# BirdNET nor the model finds them. For birds BirdNET rarely finds that the model
# has no label for. Once a model has the label it places them itself, as a hinted
# bird's best window needs no minimum score
PROBE_FALLBACK = {
    "nezpig2",  # kereru, BirdNET found it in 40 of tier1's 136 clips
}
# --agreed-windows: birds BirdNET alone can tag ("from": "birdnet") while the
# model has no label for them so can't agree. Once it has, both must find them
BIRDNET_ONLY = {
    "nezpig2",  # kereru
}
# a probe window starting within this many seconds of a BirdNET or model window
# uses that window, so birds in it share a track. Those are 1s apart
PROBE_SNAP = 0.5
# marks the tracks this script makes, so a re-run can remove them, and the
# "source" of every tag and track it makes, see build.py --auto-tags
GENERATED_BY = "auto_tagger"
SOURCE = "auto_tagger"
# what it was called before, its tracks are removed too
OLD_GENERATED_BY = {"xeno_auto_tags"}
# rms data per frame from the track's rms start (rmsdata.py), sliced for a
# window track, and the settings it was made with, copied
RMS_LISTS = ["upper_rms", "noise_rms", "bird_rms", "track_rms"]
RMS_KEYS = [
    "upper_noise_bin",
    "lower_nose_bin",
    "bird_rms_bin",
    "track_rms_bin",
    "rms_hop_length",
    "rms_sr",
]


def model_scores(track):
    """Each label's maximum over all the track's cacophony model windows"""
    windows = [w for r in track.get("cacophony-model") or [] for w in r["windows"]]
    return max_scores(windows)


def detection_code(d, taxonomy, target_scientific, label):
    """The label a BirdNET detection is, the recording's own species is the
    folder's label, None if it isn't a bird"""
    if d["scientific_name"].lower() == target_scientific:
        return label
    taxon = bc.detection_taxon(d, taxonomy)
    if taxon is None:
        return None
    return bc.training_code(taxon["code"])


def birdnet_windows(track, taxonomy, target_scientific, label, threshold):
    """{(start, end): {label: confidence}} of the track's BirdNET windows, the
    detections >= threshold in each"""
    windows = {}
    for d in track.get("birdnet") or []:
        if d["confidence"] < threshold:
            continue
        code = detection_code(d, taxonomy, target_scientific, label)
        if code is None:
            continue
        found = windows.setdefault((d["start"], d["end"]), {})
        found[code] = max(found.get(code, 0.0), d["confidence"])
    return windows


def birdnet_found(windows, threshold):
    """{label: confidence} over all the windows, detections >= threshold"""
    found = {}
    for window in windows.values():
        for code, conf in window.items():
            if conf >= threshold:
                found[code] = max(found.get(code, 0.0), conf)
    return found


def model_found(scores, thresholds, default):
    return {
        l: v
        for l, v in scores.items()
        if l not in NOT_BIRDS and v >= thresholds.get(l, default)
    }


def model_windows(track, labels, thresholds, default):
    """[(start, end)] of the track's model windows scoring any of labels at or
    over its threshold"""
    return [
        (w["start"], w["end"])
        for r in track.get("cacophony-model") or []
        for w in r["windows"]
        if any(w["scores"].get(l, 0.0) >= thresholds.get(l, default) for l in labels)
    ]


def make_tag(label, birdnet, model, secondary, model_labels):
    source = "both" if birdnet and model else "birdnet" if birdnet else "cacophony"
    tag = {
        "from": source,
        "source": SOURCE,
        "automatic": False,
        "what": label,
        "ebird_id": label,
    }
    if model_labels:
        # whether the model could have found it too, build.py --tag-from both
        # keeps BirdNET's tags of labels it couldn't
        tag["model_has_label"] = MODEL_LABEL.get(label, label) in model_labels
    if secondary:
        tag["secondary"] = True
    return tag


def auto_tag(tag):
    # one this script made, older ones only have "from"
    return tag.get("source") == SOURCE or "from" in tag


def restore(tracks):
    """The tracks without the ones this script made or its tags, shrunk ones
    with their original times back"""
    made = OLD_GENERATED_BY | {GENERATED_BY}
    kept = [t for t in tracks if t.get("generated_by") not in made]
    for t in kept:
        if "original_start" in t:
            t["start"] = t.pop("original_start")
            t["end"] = t.pop("original_end")
        if t.get("tags"):
            t["tags"] = [g for g in t["tags"] if not auto_tag(g)]
    return kept


def window_rms(track, start, end):
    """The track's rms data over start - end, empty if it has none"""
    if "upper_rms" not in track:
        return {}
    frame = track.get("rms_hop_length", 281) / track.get("rms_sr", 48000)
    # the rms data starts where the track did when it was made
    rms_start = track.get("rms_start", track.get("original_start", track["start"]))
    first = max(0, int(round((start - rms_start) / frame)))
    last = first + int(round((end - start) / frame)) + 1
    rms = {k: track[k] for k in RMS_KEYS if k in track}
    for k in RMS_LISTS:
        if k in track:
            rms[k] = track[k][first:last]
    return rms


def shrink(track, windows):
    """Shortens the track to span the windows, its times kept in original_start
    and original_end. Never longer than the track was, returns the seconds cut"""
    if not windows:
        return 0
    start = max(track["start"], min(s for s, _ in windows))
    end = min(track["end"], max(e for _, e in windows))
    cut = (start - track["start"]) + (track["end"] - end)
    if end <= start or cut <= 0.01:
        return 0
    track["original_start"] = track["start"]
    track["original_end"] = track["end"]
    track["start"] = round(start, 3)
    track["end"] = round(end, 3)
    return cut


def human_tagged(track):
    """A tag a person gave, not one from a model (cacophony's AI tags are
    "automatic") or this script"""
    return any(
        not t.get("automatic") and not auto_tag(t) for t in track.get("tags") or []
    )


def make_window(track, start, end, tags):
    """A track of exactly the BirdNET window start - end of track"""
    window = {
        "id": None,
        "start": start,
        "end": end,
        "minFreq": track.get("minFreq"),
        "maxFreq": track.get("maxFreq"),
        "automatic": False,
        "source": SOURCE,
        "generated_by": GENERATED_BY,
        # the build samples exactly this window, see audiodataset
        "window_track": True,
        "source_track": track.get("id"),
        "tags": tags,
        "birdnet": [
            d
            for d in track.get("birdnet") or []
            if d["start"] == start and d["end"] == end
        ],
    }
    # where the file starts in the original recording (tier1 clips), so the
    # build puts the window on that timeline with the recording's other clips
    for k in ("birdnet_model", "birdnet_stride", "birdnet_no_geo", "offset_start", "offset_end"):
        if k in track:
            window[k] = track[k]
    window.update(window_rms(track, start, end))
    return window


def geo_allowed(meta, a):
    """The training codes of the birds the geo model expects where and when the
    recording was made (addtracks.py saves them in birdnet_geo), None if it has
    none saved or with --no-geo, then nothing is filtered"""
    geo = meta.get("birdnet_geo") or {}
    if a.no_geo or geo.get("species") is None:
        return None
    # 0, 0 is a recording without a location and lng the same as lat a wrong
    # one (both in the Atlantic), saved by addtracks before it knew that
    if geo.get("lat") == geo.get("lng"):
        return None
    return {bc.training_code(c) for c in geo["species"]}


def geo_filter(windows, allowed, counts, keep=()):
    """The BirdNET windows without birds the geo model doesn't expect there,
    except those in keep (e.g. a xeno-canto recording's own bird)"""
    if allowed is None:
        return windows
    out = {}
    for w, found in windows.items():
        kept = {}
        for code, conf in found.items():
            if code in allowed or code in keep:
                kept[code] = conf
            else:
                counts[("not in geo", code)] += 1
        out[w] = kept
    return out


def on_norfolk(meta):
    loc = meta.get("location")
    if isinstance(loc, list):
        loc = loc[0] if loc else None
    if not isinstance(loc, dict) or loc.get("lat") is None or loc.get("lng") is None:
        return False
    return (
        NORFOLK["lat"][0] <= loc["lat"] <= NORFOLK["lat"][1]
        and NORFOLK["lng"][0] <= loc["lng"] <= NORFOLK["lng"][1]
    )


def in_australasia(meta):
    """Recorded in Australia, New Zealand or their islands, where the birds
    BIRDNET_ALIASES are from (e.g. Eurasian Bittern) don't live"""
    loc = meta.get("location")
    if isinstance(loc, list):
        loc = loc[0] if loc else None
    if not isinstance(loc, dict) or loc.get("lat") is None or loc.get("lng") is None:
        return False
    # Chatham Islands are past 180
    return loc["lat"] < -10 and (loc["lng"] >= 110 or loc["lng"] <= -170)


def model_in_window(track, label, start, end, thresholds, default):
    """Whether the model finds label in a window overlapping most of start - end"""
    return any(
        min(end, m_end) - max(start, m_start) >= MIN_MODEL_OVERLAP * (end - start)
        for m_start, m_end in model_windows(
            track, {MODEL_LABEL.get(label, label)}, thresholds, default
        )
    )


def alias_windows(windows, track, label, a, thresholds, australasia, norfolk):
    """The BirdNET windows with BIRDNET_ALIASES birds as our label for them, and
    {(window, our label): BirdNET's code}. The recording's own bird (label) is
    known to be there so needs nothing else, wherever it was recorded. Others
    need the model to find our bird in the window too, and a recording from
    australasia, elsewhere BirdNET's bird may be the right one"""
    out = {}
    aliased = {}
    for (start, end), found in windows.items():
        birds = {}
        for code, conf in found.items():
            ours = BIRDNET_ALIASES.get(code)
            if ours is not None and is_label(code, ours, norfolk):
                if ours == label or (
                    australasia
                    and model_in_window(
                        track, ours, start, end, thresholds, a.default_threshold
                    )
                ):
                    if ours not in found:
                        aliased[((start, end), ours)] = code
                    code = ours
                elif code in NORFOLK_ONLY:
                    # our bird for it isn't on Norfolk, so it's neither
                    continue
            birds[code] = max(birds.get(code, 0.0), conf)
        out[(start, end)] = birds
    return out, aliased


def agreed_windows(
    track, a, thresholds, taxonomy, model_labels, allowed, counts, norfolk=False
):
    """[(start, end, tags)] of the track's BirdNET windows where BirdNET and the
    model find the same bird, its tags those birds and as secondary the other
    birds BirdNET finds there. A BirdNET bird in BIRDNET_ALIASES agrees with
    the model having our label for it instead. BIRDNET_ONLY birds the model has
    no label for don't need it to agree"""
    windows = birdnet_windows(
        track, taxonomy, "", None, min(a.birdnet_threshold, a.secondary_threshold)
    )
    windows = geo_filter(windows, allowed, counts)
    model_wins = [
        (w["start"], w["end"], w["scores"])
        for r in track.get("cacophony-model") or []
        for w in r["windows"]
    ]
    out = []
    for (start, end), found in sorted(windows.items()):

        def model_has(code, start=start, end=end):
            label = MODEL_LABEL.get(code, code)
            threshold = thresholds.get(label, a.default_threshold)
            return any(
                min(end, m_end) - max(start, m_start) >= MIN_MODEL_OVERLAP * (end - start)
                and scores.get(label, 0.0) >= threshold
                for m_start, m_end, scores in model_wins
            )

        agreed = set()
        birdnet_only = set()
        aliased = {}
        for c, v in found.items():
            if v < a.birdnet_threshold or c in NOT_BIRDS:
                continue
            if norfolk and c in NORFOLK_ONLY:
                # our bird for it isn't on Norfolk, so it's the alias's or none
                if model_has(BIRDNET_ALIASES[c]):
                    agreed.add(BIRDNET_ALIASES[c])
                    aliased[BIRDNET_ALIASES[c]] = c
                continue
            if model_has(c):
                agreed.add(c)
                continue
            # no model_labels is a recording the model hasn't been run on
            if c in BIRDNET_ONLY and model_labels and c not in model_labels:
                agreed.add(c)
                birdnet_only.add(c)
                counts[("birdnet only", c)] += 1
                continue
            ours = BIRDNET_ALIASES.get(c)
            if ours is None or (c in NORFOLK_ONLY and not norfolk):
                continue
            if model_has(ours):
                agreed.add(ours)
                aliased[ours] = c
        if not agreed:
            continue
        tags = []
        for c in sorted(agreed):
            tag = make_tag(c, True, c not in birdnet_only, False, model_labels)
            if c in aliased and c not in found:
                tag["birdnet_alias"] = aliased[c]
            tags.append(tag)
        for c in sorted(found):
            if (
                c not in agreed
                and c not in aliased.values()
                and c not in NOT_BIRDS
                and found[c] >= a.secondary_threshold
            ):
                tag = make_tag(c, True, model_has(c), True, model_labels)
                if tag["from"] != "both":
                    # only BirdNET hears it, the build makes it a soft label
                    # (weight 0) not a hard one
                    tag["confirmed"] = False
                tags.append(tag)
        out.append((start, end, tags))
    return out


def hint_label(tag, cache):
    """Our training code of a tag, from its ebird_id or its what"""
    if tag.get("ebird_id"):
        return bc.training_code(tag["ebird_id"])
    what = tag.get("what")
    if not what:
        return None
    if what not in cache:
        try:
            cache[what] = bc.training_code(bc.training_ebird_ids(what)[0])
        except Exception:
            cache[what] = what
    return cache[what]


def hints(track, cache):
    """[(label, secondary)] of the birds people tagged on track, primaries
    first"""
    out = []
    for t in track.get("tags") or []:
        if t.get("automatic") or auto_tag(t):
            continue
        label = hint_label(t, cache)
        if label and label not in NOT_BIRDS and label not in [l for l, _ in out]:
            out.append((label, bool(t.get("secondary"))))
    return sorted(out, key=lambda h: h[1])


def is_label(code, label, norfolk):
    """Whether BirdNET's code (a training code) is our label, directly or
    through BIRDNET_ALIASES"""
    if code in NORFOLK_ONLY:
        # on Norfolk only ever the alias, elsewhere never
        return BIRDNET_ALIASES[code] == label if norfolk else code == label
    return code == label or BIRDNET_ALIASES.get(code) == label


def track_birdnet(track, meta):
    """The track's BirdNET detections, else the recording's ones inside the
    track (tier1 clips have them on the recording)"""
    if track.get("birdnet"):
        return track["birdnet"]
    return [
        d
        for d in meta.get("birdnet") or []
        if d["start"] >= track["start"] - 0.01 and d["end"] <= track["end"] + 0.01
    ]


def probe_window(track, meta, label, cache):
    """((start, end), score) of the probe's window of a bird people tagged on
    track, None if it has none or the probe scored the bird under
    write_best_windows.py --min-score in every window. From the clip's
    confirmed-tracks, its own or the _secondary ones made from it"""
    scored = list(track.get("primary_starts") or []) if any(
        hint_label(t, cache) == label
        for t in track.get("tags") or []
        if not t.get("secondary")
    ) else [
        s
        for what, starts in (track.get("secondary_starts") or {}).items()
        if hint_label({"what": what}, cache) == label
        for s in starts
    ]
    if not scored:
        return None
    found = [
        ((c["start"], c["end"]), c["score"])
        for c in meta.get("confirmed-tracks") or []
        if c.get("source_track") == track.get("id")
        and c.get("score") is not None
        and any(hint_label(t, cache) == label for t in c.get("tags") or [])
    ]
    return max(found, key=lambda f: f[1], default=None)


def hinted_windows(track, meta, a, thresholds, taxonomy, cache, counts, norfolk=False):
    """[(start, end, tags)] for a track people tagged: each bird they tagged
    put on the window it is most likely in, BirdNET's highest scoring window of
    it (>= --hint-birdnet), else the model's highest (>= --hint-model), and on
    every other window where BirdNET (>= --birdnet-threshold) or the model (>=
    the label's threshold) finds it too. Each tag's "from" says which found it
    in that window: both, birdnet or cacophony. Birds sharing a window share
    it, the primaries' best window first. PROBE_FALLBACK birds neither places are
    put on the probe's window ("from" probe). Birds nothing places are soft
    ("confirmed": false) secondary tags of the primaries' window. [] if no
    primary is placed"""
    detections = []
    for d in track_birdnet(track, meta):
        code = detection_code(d, taxonomy, "", None)
        if code is not None:
            detections.append((code, d))
    model_wins = [
        w for r in track.get("cacophony-model") or [] for w in r["windows"]
    ]

    def key(start, end):
        return (round(max(track["start"], start), 3), round(min(track["end"], end), 3))

    # every window BirdNET or the model judged, where a bird can be found too
    grid = {key(d["start"], d["end"]) for _, d in detections}
    grid |= {key(w["start"], w["end"]) for w in model_wins}
    grid = sorted(w for w in grid if w[1] > w[0])

    def birdnet_in(label, window):
        """(confidence, BirdNET's code) of label's best detection in window"""
        found = [
            (d["confidence"], code)
            for code, d in detections
            if key(d["start"], d["end"]) == window and is_label(code, label, norfolk)
        ]
        return max(found, default=(0.0, None))

    def model_in(label, window):
        """The model's best score of label in a window overlapping most of window"""
        model_label = MODEL_LABEL.get(label, label)
        start, end = window
        return max(
            (
                w["scores"].get(model_label, 0.0)
                for w in model_wins
                if min(end, w["end"]) - max(start, w["start"])
                >= MIN_MODEL_OVERLAP * (end - start)
            ),
            default=0.0,
        )

    def found_tag(label, kind, window, placed):
        bn, code = birdnet_in(label, window)
        md = model_in(label, window)
        model_has = md >= thresholds.get(MODEL_LABEL.get(label, label), a.default_threshold)
        if placed == "best":
            # BirdNET placed it, however sure, else the model did (BirdNET
            # never found it), however sure
            birdnet = code is not None and bn >= a.hint_birdnet
            model_has = model_has or not birdnet
        else:
            # elsewhere only where BirdNET or the model is sure of it
            birdnet = bn >= a.birdnet_threshold
            if not birdnet and not model_has:
                return None
        tag = make_tag(label, birdnet, model_has, False, None)
        tag["hint"] = kind
        tag["placed"] = placed
        # found in this window by BirdNET or the model, a label
        tag["confirmed"] = True
        tag["score"] = round(bn if birdnet else md, 4)
        if birdnet and code != label:
            tag["birdnet_alias"] = code
        return tag

    windows = {}
    unplaced = []
    for label, secondary in hints(track, cache):
        kind = "secondary" if secondary else "primary"
        found = [
            (d["confidence"], key(d["start"], d["end"]))
            for code, d in detections
            if is_label(code, label, norfolk) and d["confidence"] >= a.hint_birdnet
        ]
        if not found:
            model_label = MODEL_LABEL.get(label, label)
            found = [
                (w["scores"][model_label], key(w["start"], w["end"]))
                for w in model_wins
                if w["scores"].get(model_label, -1) >= a.hint_model
            ]
        if not found and label in PROBE_FALLBACK:
            probe = probe_window(track, meta, label, cache)
            if probe is not None:
                window, score = key(*probe[0]), probe[1]
                near = min(grid, key=lambda w: abs(w[0] - window[0]), default=None)
                if (
                    near is not None
                    and abs(near[0] - window[0]) <= PROBE_SNAP
                    and abs(near[1] - window[1]) <= PROBE_SNAP
                ):
                    window = near
                tag = make_tag(label, False, False, False, None)
                tag["from"] = "probe"
                tag["hint"] = kind
                tag["placed"] = "best"
                tag["confirmed"] = True
                tag["score"] = score
                counts[("hint placed", f"{kind} probe")] += 1
                counts[("hint placed by probe", label)] += 1
                windows.setdefault(window, []).append(tag)
                continue
        if not found:
            counts[("hint not placed", f"{label} {kind}")] += 1
            unplaced.append((label, kind))
            continue
        # highest score, the earliest of equals
        _, best = max(found, key=lambda f: (f[0], -f[1][0]))
        tag = found_tag(label, kind, best, "best")
        counts[("hint placed", f"{kind} {tag['from']}")] += 1
        windows.setdefault(best, []).append(tag)
        for window in grid:
            if window == best:
                continue
            tag = found_tag(label, kind, window, "also")
            if tag is None:
                continue
            counts[("hint also found", f"{kind} {tag['from']}")] += 1
            windows.setdefault(window, []).append(tag)
    first = next(
        (
            w
            for w, tags in windows.items()
            if any(t["hint"] == "primary" and t["placed"] == "best" for t in tags)
        ),
        None,
    )
    if first is None:
        counts[("hint tracks", "primary not placed")] += 1
        return []
    for label, kind in unplaced:
        # somewhere in the clip, as a person said, but nothing says it is in
        # this window: a soft label of its samples (weight 0), never a label
        tag = make_tag(label, False, False, True, None)
        tag["from"] = "hint"
        tag["hint"] = kind
        tag["confirmed"] = False
        windows[first].append(tag)
    order = [first] + sorted(w for w in windows if w != first)
    counts[("hint tracks", f"{len(order)} made")] += 1
    return [(s, e, windows[(s, e)]) for s, e in order]


def tag_recording(txt, label, a, thresholds, taxonomy, counts):
    with open(txt) as f:
        meta = json.load(f)
    key = "Tracks" if "Tracks" in meta or "tracks" not in meta else "tracks"
    tracks = restore(meta.get(key) or [])
    if a.restore_only:
        meta[key] = tracks
        if not a.dry_run:
            with open(txt, "w") as f:
                json.dump(meta, f, indent=4)
        return
    # cacophony recordings have "additionalMetadata": "" rather than a dict
    extra = meta.get("additionalMetadata")
    extra = extra if isinstance(extra, dict) else {}
    target_scientific = (extra.get("scientific") or "").lower()
    model_label = MODEL_LABEL.get(label, label)
    # the model's labels, from its scores on any track
    model_labels = {l for t in tracks for l in model_scores(t)}
    ids = [t.get("id") for t in tracks]
    next_id = max(ids) + 1 if ids and all(isinstance(i, int) for i in ids) else None
    window_list = []
    allowed = geo_allowed(meta, a)
    if a.hinted:
        # ids from the track they came from, tier1 ids are only unique in a clip
        next_id = None
        norfolk = on_norfolk(meta)
        cache = {}
        for track in tracks:
            if not human_tagged(track):
                continue
            # build.py --skip-track-sources leaves these out, as the window
            # tracks made from them replace them
            track["source"] = a.original_source
            for start, end, wtags in hinted_windows(
                track, meta, a, thresholds, taxonomy, cache, counts, norfolk
            ):
                window = make_window(track, start, end, wtags)
                # build.py uses these in place of the track they came from
                window["hinted"] = True
                window_list.append(window)
    elif a.agreed_windows:
        # our own recordings' track ids are database ids, so the windows get
        # ids that can't clash with them
        next_id = None
        made = set()
        norfolk = on_norfolk(meta)
        for track in tracks:
            if human_tagged(track):
                counts[("human tagged", "")] += 1
                continue
            for start, end, wtags in agreed_windows(
                track, a, thresholds, taxonomy, model_labels, allowed, counts, norfolk
            ):
                if (start, end) in made:
                    # overlapping tracks share BirdNET windows
                    continue
                made.add((start, end))
                for t in wtags:
                    kind = "window secondary" if t.get("secondary") else "agreed"
                    counts[(kind, t["what"])] += 1
                    if t.get("birdnet_alias"):
                        counts[("alias", f"{t['birdnet_alias']} -> {t['what']}")] += 1
                window_list.append(make_window(track, start, end, wtags))
    for track in [] if a.agreed_windows or a.hinted else tracks:
        if human_tagged(track):
            # someone has tagged it, e.g. a cacophony recording, leave it be
            counts[("human tagged", "")] += 1
            continue
        scores = model_scores(track)
        windows = birdnet_windows(
            track,
            taxonomy,
            target_scientific,
            label,
            min(a.birdnet_threshold, a.secondary_threshold),
        )
        windows, aliased = alias_windows(
            windows, track, label, a, thresholds, in_australasia(meta), on_norfolk(meta)
        )
        for (_, ours), code in aliased.items():
            counts[("alias", f"{code} -> {ours}")] += 1
        # the folder's own bird was recorded there, never filtered, nor birds
        # found through an alias, which the model or the folder agrees with
        windows = geo_filter(
            windows, allowed, counts, keep={label} | {ours for _, ours in aliased}
        )
        bn = birdnet_found(windows, a.birdnet_threshold)
        model = model_found(scores, thresholds, a.default_threshold)
        model_target = scores.get(model_label, 0.0) >= thresholds.get(
            model_label, a.default_threshold
        )

        tags = [t for t in track.get("tags", []) if "from" not in t]
        main_tags = []
        if label in bn or model_target:
            main_tags = [make_tag(label, label in bn, model_target, False, model_labels)]
            counts[(label, main_tags[0]["from"])] += 1
        elif a.both_tags:
            # no target, only birds both BirdNET and the model find
            agreed = sorted((set(bn) & set(model)) - {label, model_label})
            main_tags = [make_tag(l, True, True, False, model_labels) for l in agreed]
            for l in agreed:
                counts[("both-only", l)] += 1
        if not main_tags:
            # tracks without main tags get no tags, not even secondaries
            track["tags"] = tags
            continue
        tags.extend(main_tags)
        main = {t["what"] for t in main_tags} | (
            {model_label} if label in {t["what"] for t in main_tags} else set()
        )

        others = set(bn) | set(model) if a.model_secondary else set(bn)
        if a.window_tracks:
            # BirdNET's secondaries go on window tracks, the model's alone stay
            # here as their windows aren't BirdNET's
            others = set(model) - set(bn) if a.model_secondary else set()
        for other in sorted(others - main):
            tag = make_tag(other, other in bn, other in model, True, model_labels)
            if tag["from"] != "both":
                # only one of them hears it, a soft label (weight 0) in the build
                tag["confirmed"] = False
            tags.append(tag)
            counts[("secondary", tag["from"])] += 1
        track["tags"] = tags

        # shrink first so window tracks only get the main tags where the main
        # bird was found
        if a.shrink_tracks:
            found_in = [
                w
                for w, found in windows.items()
                if any(found.get(l, 0.0) >= a.birdnet_threshold for l in main)
            ]
            found_in += model_windows(track, main, thresholds, a.default_threshold)
            length = track["end"] - track["start"]
            cut = shrink(track, found_in)
            if cut:
                counts[("shrunk", "")] += 1
                counts[("shrunk seconds", "")] += cut
                counts[("shrunk from seconds", "")] += length

        if a.window_tracks:
            # where the model found each main tag
            main_model_windows = {
                t["what"]: model_windows(
                    track,
                    {MODEL_LABEL.get(t["what"], t["what"])},
                    thresholds,
                    a.default_threshold,
                )
                for t in main_tags
            }
            for (start, end), found in sorted(windows.items()):
                birds = sorted(
                    c for c, v in found.items() if v >= a.secondary_threshold and c not in main
                )
                if not birds:
                    continue
                # only the main tags found in this window
                wtags = [
                    dict(t)
                    for t in main_tags
                    if found.get(t["what"], 0.0) >= a.birdnet_threshold
                    or any(
                        min(end, m_end) - max(start, m_start)
                        >= MIN_MODEL_OVERLAP * (end - start)
                        for m_start, m_end in main_model_windows[t["what"]]
                    )
                ]
                has_main = bool(wtags)
                for bird in birds:
                    # the model has to find it in this window, not just
                    # somewhere on the track
                    model_has = bird not in NOT_BIRDS and model_in_window(
                        track, bird, start, end, thresholds, a.default_threshold
                    )
                    # with none of the track's main tags here, birds both find
                    # are the window's main tags, as --agreed-windows does. The
                    # build doesn't use a track without one
                    secondary = has_main or not model_has
                    tag = make_tag(bird, True, model_has, secondary, model_labels)
                    if tag["from"] != "both":
                        # only BirdNET hears it here, a soft label (weight 0)
                        # in the build
                        tag["confirmed"] = False
                    if ((start, end), bird) in aliased:
                        tag["birdnet_alias"] = aliased[((start, end), bird)]
                    wtags.append(tag)
                    kind = "window secondary" if secondary else "window main"
                    counts[(kind, tag["from"])] += 1
                window_list.append(make_window(track, start, end, wtags))

    for i, window in enumerate(window_list):
        if next_id is not None:
            window["id"] = next_id + i
        elif window.get("hinted"):
            # 3_hint0 the primaries' window of track 3, 3_hint1 another
            n = sum(
                1
                for w in window_list[:i]
                if w.get("hinted") and w["source_track"] == window["source_track"]
            )
            window["id"] = f"{window['source_track']}_hint{n}"
        else:
            window["id"] = f"{window['source_track']}_auto{i}"
    meta[key] = tracks + window_list
    counts[("tracks", "")] += len(tracks)
    counts[("window tracks", "")] += len(window_list)
    if not a.dry_run:
        with open(txt, "w") as f:
            json.dump(meta, f, indent=4)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "dirs",
        nargs="+",
        help="Label folders, each named by its label, or metadata .txt files of one",
    )
    p.add_argument(
        "--label", help="The label of .txt files given directly, default their folder's name"
    )
    p.add_argument("--thresholds", help="Model metadata.txt or confusion .npz")
    p.add_argument("--default-threshold", type=float, default=0.5)
    p.add_argument("--birdnet-threshold", type=float, default=0.5)
    p.add_argument(
        "--secondary-threshold",
        type=float,
        help="BirdNET confidence for a secondary, default --birdnet-threshold",
    )
    p.add_argument(
        "--taxonomy",
        default=str(Path(__file__).parent.parent / "eBird_taxonomy_v2024.csv"),
    )
    p.add_argument(
        "--model-secondary",
        action="store_true",
        help="Also tag other birds only the model finds as secondary",
    )
    p.add_argument(
        "--both-tags",
        action="store_true",
        help="Tag tracks without the folder's bird with the birds BirdNET and "
        "the model both find on them",
    )
    p.add_argument(
        "--window-tracks",
        action="store_true",
        help="Put BirdNET's secondaries on new tracks of the window they were "
        "found in, with the track's main tags, rather than on the whole track",
    )
    p.add_argument(
        "--shrink-tracks",
        action="store_true",
        help="Shorten tracks to the windows their main tags were found in",
    )
    p.add_argument(
        "--restore-only",
        action="store_true",
        help="Only undo an earlier run: remove its window tracks and give shrunk "
        "tracks their original times back, e.g. before addtracks.py redoes "
        "BirdNET on the tracks",
    )
    p.add_argument(
        "--agreed-windows",
        action="store_true",
        help="Tag no folder's bird, only make tracks of the BirdNET windows where "
        "BirdNET and the model agree on a bird (e.g. for our own recordings), "
        "folders are searched recursively",
    )
    p.add_argument(
        "--no-geo",
        action="store_true",
        help="Don't drop BirdNET birds the geo model doesn't expect at the "
        "recording's location and week (addtracks.py saves them in birdnet_geo)",
    )
    p.add_argument(
        "--hinted",
        action="store_true",
        help="For tracks people tagged (e.g. tier1): put each bird they tagged "
        "on its most likely window, BirdNET's else the model's, folders are "
        "searched recursively",
    )
    p.add_argument(
        "--hint-birdnet",
        type=float,
        default=0.0,
        help="With --hinted, the BirdNET confidence a window needs to place a "
        "bird, else the model places it",
    )
    p.add_argument(
        "--hint-model",
        type=float,
        default=0.0,
        help="With --hinted, the model score a window needs to place a bird "
        "BirdNET didn't",
    )
    p.add_argument(
        "--original-source",
        default="tier1",
        help='With --hinted, the "source" given to the tracks the hints came '
        "from, for build.py --skip-track-sources",
    )
    p.add_argument("--dry-run", action="store_true", help="Count, don't write")
    a = p.parse_args()
    if a.secondary_threshold is None:
        a.secondary_threshold = a.birdnet_threshold

    thresholds = load_thresholds(a.thresholds, a.default_threshold) if a.thresholds else {}
    taxonomy = bc.load_taxonomy(a.taxonomy)
    groups = {}
    for d in map(Path, a.dirs):
        if d.is_dir() and a.hinted:
            groups.setdefault("hinted", []).extend(sorted(d.rglob("*.txt")))
        elif d.is_dir() and a.agreed_windows:
            groups.setdefault("agreed", []).extend(sorted(d.rglob("*.txt")))
        elif d.is_dir():
            groups.setdefault(d.name, []).extend(sorted(d.glob("*.txt")))
        elif d.suffix == ".txt":
            groups.setdefault(a.label or d.resolve().parent.name, []).append(d)
    for label, files in groups.items():
        counts = Counter()
        print(f"{label}: {len(files)} files", flush=True)
        for i, txt in enumerate(files, 1):
            if i % 50 == 0:
                print(f"  {label} {i}/{len(files)}", flush=True)
            try:
                tag_recording(txt, label, a, thresholds, taxonomy, counts)
            except (json.JSONDecodeError, UnicodeDecodeError, KeyError) as e:
                print(f"{txt} skipped: {e!r}", flush=True)
        tagged = {k[1]: v for k, v in counts.items() if k[0] == label}
        secondary = {k[1]: v for k, v in counts.items() if k[0] == "secondary"}
        not_geo = {k[1]: v for k, v in counts.items() if k[0] == "not in geo"}
        if not_geo:
            print(
                f"  BirdNET birds dropped as the geo model doesn't expect them there"
                f" (windows): {dict(sorted(not_geo.items(), key=lambda kv: -kv[1]))}",
                flush=True,
            )
        if counts[("human tagged", "")]:
            print(
                f"  {counts[('human tagged', '')]} human tagged tracks left as they were",
                flush=True,
            )
        if a.hinted:
            for kind in (
                "hint tracks",
                "hint placed",
                "hint placed by probe",
                "hint also found",
                "hint not placed",
            ):
                found = {k[1]: v for k, v in counts.items() if k[0] == kind}
                print(f"  {kind}: {dict(sorted(found.items()))}", flush=True)
            print(f"  {counts[('window tracks', '')]} hinted window tracks", flush=True)
            continue
        if a.agreed_windows:
            tagged, secondary = {}, {}
        print(
            f"{label}: {counts[('tracks', '')]} tracks, {sum(tagged.values())} tagged"
            f" {tagged}, {sum(secondary.values())} secondary tags {secondary}",
            flush=True,
        )
        both = {k[1]: v for k, v in counts.items() if k[0] == "both-only"}
        if a.both_tags:
            print(f"  tagged only by both models agreeing: {both}", flush=True)
        if a.agreed_windows:
            only = {k[1]: v for k, v in counts.items() if k[0] == "birdnet only"}
            print(f"  windows with a bird only BirdNET can find: {only}", flush=True)
            agreed = {k[1]: v for k, v in counts.items() if k[0] == "agreed"}
            window_secondary = {
                k[1]: v for k, v in counts.items() if k[0] == "window secondary"
            }
            print(
                f"  {counts[('window tracks', '')]} agreed window tracks {agreed},"
                f" secondaries {window_secondary}",
                flush=True,
            )
            aliases = {k[1]: v for k, v in counts.items() if k[0] == "alias"}
            print(f"  agreed through BirdNET_ALIASES: {aliases}", flush=True)
        elif a.window_tracks:
            window_secondary = {
                k[1]: v for k, v in counts.items() if k[0] == "window secondary"
            }
            print(
                f"  {counts[('window tracks', '')]} window tracks, secondaries"
                f" {window_secondary}",
                flush=True,
            )
        if not a.agreed_windows:
            aliases = {k[1]: v for k, v in counts.items() if k[0] == "alias"}
            window_main = {k[1]: v for k, v in counts.items() if k[0] == "window main"}
            print(f"  found through BIRDNET_ALIASES (windows): {aliases}", flush=True)
            print(f"  main tags on window tracks without the track's: {window_main}", flush=True)
        if a.shrink_tracks:
            n = counts[("shrunk", "")]
            print(
                f"  {n} tracks shrunk, {counts[('shrunk seconds', '')]:.0f}s of"
                f" {counts[('shrunk from seconds', '')]:.0f}s cut",
                flush=True,
            )


if __name__ == "__main__":
    main()
