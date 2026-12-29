"""Per track CSV of a cacophony model's tags next to BirdNET's birds, scored as
in scoring-rules.md:

  model    each label scored by its maximum over the track's windows, every
           bird label at or over its threshold is tagged, with no tag but 2 or
           more bird labels >= --bird-x the track is "bird"
  BirdNET  per track results (track["birdnet"] from addtracks.py), a bird
           >= --birdnet-bird means a bird is present, a species
           >= --birdnet-species means that species is present

With --segments-out also a CSV of each track split where the model's tags
change. Each model window gets its tags by the same rules (its own scores),
consecutive windows with the same tags are merged into one segment spanning
them, e.g. windows 0-3 eurbla, 2-5 eurbla make one 0-5 segment but 0-3 eurbla,
2-5 comcha make two (0-3 and 2-5, overlapping as the windows do). BirdNET's
detections are then added to each segment they overlap.

--model is the model's directory, its name is the key the predictions are
saved under on the tracks (predicttracks.py) and its per label thresholds are
its confusion-val_pr_auc-thresholds-matches.npz (labels, thresholds, called
confusion-val_loss in models trained before it was renamed), or the
original_thresholds in its metadata.txt if there is no .npz. The CSV goes to
<model dir>/birdnet-comparisons/<model name>-birdnet-tracks.csv unless --out is
given e.g.

python3 scripts/cap_birdnet_csv.py --dir summit-road/metadata \\
    --model ~/cacophony/classifier-data/audio-training/spect/v14/spectv14Cap \\
    --segments-out summit-road/spectv14Cap-birdnet-segments.csv
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from summit_night_calls import NOT_BIRDS, NZ  # noqa: E402
import birdnetcompare as bc  # noqa: E402

THRESHOLDS = "confusion-val_pr_auc-thresholds-matches.npz"
# what it was called before, tuned with the same val_pr_auc weights
OLD_THRESHOLDS = "confusion-val_loss-thresholds-matches.npz"


def load_thresholds(path, default):
    """{label: threshold} from a model metadata.txt or confusion .npz"""
    path = Path(path).expanduser()
    if path.suffix == ".npz":
        d = np.load(path)
        return {str(l): float(t) for l, t in zip(d["labels"], d["thresholds"])}
    with open(path) as f:
        meta = json.load(f)
    thresholds = meta.get("original_thresholds") or meta.get("thresholds")
    if not isinstance(thresholds, dict):
        sys.exit(f"No per label thresholds in {path}")
    labels = meta.get("labels") or meta.get("ebird_labels") or []
    return {l: float(thresholds.get(l, default)) for l in labels} | {
        l: float(v) for l, v in thresholds.items()
    }


def max_scores(windows):
    """Each label's maximum over the windows"""
    scores = {}
    for w in windows:
        for label, p in w["scores"].items():
            scores[label] = max(scores.get(label, 0.0), p)
    return scores


def birdnet_detections(track, taxonomy):
    """[(start, end, label code, confidence, common name)] of BirdNET's bird
    detections on the track, non birds (frogs, insects, mammals) left out"""
    found = []
    for d in track.get("birdnet") or []:
        taxon = bc.detection_taxon(d, taxonomy)
        if taxon is not None:
            code = bc.training_code(taxon["code"])
            found.append((d["start"], d["end"], code, d["confidence"], d["common_name"]))
    return found


def birdnet_birds(detections, start=None, end=None):
    """{label code: (highest confidence, common name)} of the detections,
    only those overlapping start-end if given"""
    birds = {}
    for d_start, d_end, code, conf, name in detections:
        if start is not None and (d_end <= start or d_start >= end):
            continue
        if code not in birds or conf > birds[code][0]:
            birds[code] = (conf, name)
    return birds


def assign_best(detections, spans):
    """[detections per span], each detection only in the span it overlaps
    most (the first on a tie), none if it overlaps no span"""
    per_span = [[] for _ in spans]
    for d in detections:
        overlaps = [min(d[1], e) - max(d[0], s) for s, e in spans]
        best = max(range(len(spans)), key=lambda i: overlaps[i])
        if overlaps[best] > 0:
            per_span[best].append(d)
    return per_span


class Scorer:
    def __init__(self, args, thresholds):
        self.a = args
        self.thresholds = thresholds

    def threshold(self, label):
        return self.thresholds.get(label, self.a.default_threshold)

    def tags(self, scores):
        """(bird labels at or over their threshold, best first, "bird" rule,
        bird labels best first)"""
        birds = sorted(
            ((l, v) for l, v in scores.items() if l not in NOT_BIRDS),
            key=lambda x: -x[1],
        )
        tagged = [(l, v) for l, v in birds if v >= self.threshold(l)]
        bird = not tagged and sum(v >= self.a.bird_x for _, v in birds) >= 2
        return tagged, bird, birds

    def row(self, scores, birdnet):
        """The model and BirdNET columns of a track or segment"""
        a, m = self.a, self.a.name
        tagged, bird, birds = self.tags(scores)
        bn = sorted(birdnet.items(), key=lambda x: -x[1][0])
        top_l, top_v = birds[0] if birds else ("", None)
        bn_conf = bn[0][1][0] if bn else None
        return {
            f"birdnet_birds>={a.birdnet_species}": ";".join(
                f"{name} ({l}) {c:.2f}" for l, (c, name) in bn if c >= a.birdnet_species
            ),
            f"{m}_labels>=threshold": ";".join(f"{l} {v:.2f}" for l, v in tagged),
            f"{m}_label_thresholds": ";".join(
                f"{l} {self.threshold(l):.2f}" for l, _ in tagged
            ),
            f"{m}_bird (no label, 2 birds>={a.bird_x})": "bird" if bird else "",
            f"{m}_top_bird": top_l,
            f"{m}_top_score": round(top_v, 2) if birds else "",
            f"{m}_top_threshold": round(self.threshold(top_l), 2) if birds else "",
            "birdnet_top_bird": f"{bn[0][1][1]} ({bn[0][0]})" if bn else "",
            "birdnet_top_conf": round(bn_conf, 2) if bn else "",
            "birdnet_top_meets": (
                "species"
                if bn and bn_conf >= a.birdnet_species
                else "bird"
                if bn and bn_conf >= a.birdnet_bird
                else ""
            ),
        }

    def window_key(self, window):
        """What a window is tagged, segments are runs of equal keys"""
        tagged, bird, _ = self.tags(window["scores"])
        if tagged:
            return tuple(sorted(l for l, _ in tagged))
        return ("bird",) if bird else ()

    def segments(self, windows):
        """[[windows]] runs of consecutive windows with the same tags"""
        runs = []
        for w in sorted(windows, key=lambda w: w["start"]):
            key = self.window_key(w)
            if runs and runs[-1][0] == key:
                runs[-1][1].append(w)
            else:
                runs.append((key, [w]))
        return [ws for _, ws in runs]


def write_csv(path, rows):
    rows.sort(key=lambda r: r.pop("_sort"))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dir", default="summit-road/metadata")
    p.add_argument(
        "--model",
        required=True,
        help="Model directory, its name is the prediction key on the tracks and"
        " its thresholds are read from it",
    )
    p.add_argument("--default-threshold", type=float, default=0.5)
    p.add_argument("--bird-x", type=float, default=0.3)
    p.add_argument("--birdnet-bird", type=float, default=0.2)
    p.add_argument("--birdnet-species", type=float, default=0.5)
    p.add_argument(
        "--taxonomy",
        default=str(Path(__file__).parent.parent / "eBird_taxonomy_v2024.csv"),
    )
    p.add_argument(
        "--out",
        help="Default <model dir>/birdnet-comparisons/<model name>-birdnet-tracks.csv",
    )
    p.add_argument(
        "--segments-out", help="Also write tracks split where the model's tags change"
    )
    p.add_argument(
        "--birdnet-assign",
        choices=["all", "best"],
        default="all",
        help="Segments overlap as the model's windows do, all gives a BirdNET"
        " detection to every segment it overlaps, best only to the one it"
        " overlaps most",
    )
    a = p.parse_args()

    model_dir = Path(a.model).expanduser()
    if model_dir.is_file():
        model_dir = model_dir.parent
    if not model_dir.is_dir():
        sys.exit(f"No model directory {model_dir}")
    a.name = model_dir.resolve().name
    thresholds = model_dir / THRESHOLDS
    if not thresholds.exists():
        thresholds = model_dir / OLD_THRESHOLDS
    if not thresholds.exists():
        thresholds = model_dir / "metadata.txt"
    if not thresholds.exists():
        sys.exit(f"No {THRESHOLDS} or metadata.txt in {model_dir}")
    if a.out is None:
        a.out = str(model_dir / "birdnet-comparisons" / f"{a.name}-birdnet-tracks.csv")
    print(f"{a.name} predictions with thresholds from {thresholds}")

    scorer = Scorer(a, load_thresholds(thresholds, a.default_threshold))
    taxonomy = bc.load_taxonomy(a.taxonomy)

    rows, seg_rows = [], []
    skipped = 0
    for txt in sorted(Path(a.dir).expanduser().rglob("*.txt")):
        try:
            with open(txt) as f:
                rec = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(rec, dict) or "id" not in rec:
            continue
        rec_dt = None
        if rec.get("recordingDateTime"):
            rec_dt = datetime.fromisoformat(
                rec["recordingDateTime"].replace("Z", "+00:00")
            ).astimezone(NZ)

        def when(seconds):
            if rec_dt is None:
                return "", datetime.min.replace(tzinfo=NZ)
            ts = rec_dt + timedelta(seconds=seconds)
            return ts.strftime("%Y-%m-%d %H:%M:%S"), ts

        for t in rec.get("Tracks") or rec.get("tracks") or []:
            windows = (t.get(a.name) or {}).get("windows")
            if "start" not in t or "birdnet" not in t or not windows:
                skipped += 1
                continue
            detections = birdnet_detections(t, taxonomy)
            nz, ts = when(t["start"])
            rows.append(
                {
                    "rec_id": rec["id"],
                    "track_id": t["id"],
                    "start": round(t["start"], 2),
                    "end": round(t["end"], 2),
                    "datetime_nz": nz,
                }
                | scorer.row(max_scores(windows), birdnet_birds(detections))
                | {"_sort": (ts, rec["id"], t["id"])}
            )
            if a.segments_out is None:
                continue
            segments = scorer.segments(windows)
            spans = [(seg[0]["start"], seg[-1]["end"]) for seg in segments]
            if a.birdnet_assign == "best":
                seg_birdnet = [birdnet_birds(d) for d in assign_best(detections, spans)]
            else:
                seg_birdnet = [birdnet_birds(detections, s, e) for s, e in spans]
            for i, seg in enumerate(segments):
                start, end = spans[i]
                nz, ts = when(start)
                seg_rows.append(
                    {
                        "rec_id": rec["id"],
                        "track_id": t["id"],
                        "segment": i,
                        "segments": len(segments),
                        "start": round(start, 2),
                        "end": round(end, 2),
                        "windows": len(seg),
                        "datetime_nz": nz,
                    }
                    | scorer.row(max_scores(seg), seg_birdnet[i])
                    | {"_sort": (ts, rec["id"], t["id"], i)}
                )
    if not rows:
        sys.exit(f"No tracks with birdnet and {a.name} predictions in {a.dir}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write_csv(a.out, rows)
    print(f"Wrote {len(rows)} tracks to {a.out}, skipped {skipped} without birdnet or {a.name}")
    if a.segments_out:
        Path(a.segments_out).parent.mkdir(parents=True, exist_ok=True)
        write_csv(a.segments_out, seg_rows)
        split = sum(r["segments"] > 1 for r in seg_rows if r["segment"] == 0)
        print(
            f"Wrote {len(seg_rows)} segments to {a.segments_out},"
            f" {split} tracks split in more than one"
        )


if __name__ == "__main__":
    main()
