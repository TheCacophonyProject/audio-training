"""Fills in missing metadata for a directory of recordings, see addtracks.md.

Per recording, each step only runs when its version key is missing or old, so
the script can be re-run and resumes where it left off:
  signal      identifytracks.signal_noise, same settings as audio-analysis
  Tracks      get_tracks_from_signals, only when a recording has no Tracks
  rms         rmsdata.add_rms_data_to_tracks
  birdnet     per track, saved in track["birdnet"]
  perch       per track window, saved as shards in --out like perchembed.py
  cacophony   per track window, saved in track["cacophony-model"]

--overwrite only redoes the cacophony model, replacing all its earlier results.
--redo-birdnet redoes BirdNET on tracks run with a different window spacing
(e.g. after changing --birdnet-overlap), still resuming where it left off.
"""

import os


import argparse
import contextlib
import csv
import functools
import io
import json
import logging
import math
import multiprocessing
import warnings
from datetime import datetime
from pathlib import Path

import audioread.ffdec  # Use ffmpeg decoder
import librosa

# m4a can't be read by soundfile so librosa falls back to its deprecated
# audioread loader, which warns on every file. Set at import so spawned worker
# processes, which don't inherit the parent's filters, get them too
warnings.filterwarnings("ignore", message="PySoundFile failed")
warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")
import numpy as np

from identifytracks import Signal, get_end, get_tracks_from_signals, signal_noise

AUDIO_EXTS = [".flac", ".wav", ".m4a", ".mp3", ".ogg"]
SR = 48000
TOP_FREQ = SR / 2

# 2.0 is identifytracks.signal_noise with audio-analysis settings, 1.x was
# otherdata.signal_noise (n_fft 4096 and no minimum size)
SIGNAL_VERSION = 2.0
# marks Tracks made by this script, so they can be remade when signals change
GENERATED_BY = "addtracks"

PERCH_MODEL = "perch_v2"
PERCH_FIELDNAMES = [
    "index",
    "file",
    "recording_id",
    "track_id",
    "manual_tags",
    "track_start",
    "track_end",
    "perch_start",
    "perch_end",
    "perch_model",
]


def load_recording(file, resample=SR):
    # librosa.load(file) gives strange results on some m4a, same as audiowriter
    aro = audioread.ffdec.FFmpegAudioFile(file)
    frames, sr = librosa.load(aro, sr=None)
    aro.close()
    if resample is not None and resample != sr:
        frames = librosa.resample(frames, orig_sr=sr, target_sr=resample)
        sr = resample
    return frames, sr


def find_audio(root):
    # any case, xeno-canto files can be .MP3 or .WAV
    return sorted(
        p
        for p in Path(root).rglob("*")
        if p.suffix.lower() in AUDIO_EXTS and p.is_file()
    )


def write_meta(txt, meta):
    # temp file then rename so a crash never leaves half a metadata file
    tmp = txt.with_name(txt.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=4)
    tmp.replace(txt)


def windows(start, end, length, stride, duration):
    """Model context length windows over a track. A track shorter than the
    context gets one window centred on it, kept inside the recording. Longer
    tracks get the fewest windows at most stride apart that cover the track,
    spread evenly from the track start to the track end, so windows overlap by
    at least length - stride and the last one isn't a near copy of the one
    before"""
    end = min(end, duration)
    # rounded so float error doesn't add a window e.g. 10.0000001s, a track a
    # hair longer than the context (0 gaps) gets the one centred window
    gaps = math.ceil(round((end - start - length) / stride, 3))
    if end - start <= length or gaps <= 0:
        centre = (start + end) / 2
        w_start = max(0, min(centre - length / 2, duration - length))
        return [(w_start, w_start + length)]
    step = (end - start - length) / gaps
    return [(start + i * step, start + i * step + length) for i in range(gaps + 1)]


def clip(y, sr, start, length):
    """length seconds from start, recordings shorter than this are padded
    either side so the audio stays centred"""
    size = int(round(length * sr))
    first = max(0, int(round(start * sr)))
    chunk = y[first : first + size]
    missing = size - len(chunk)
    if missing > 0:
        chunk = np.pad(chunk, (missing // 2, missing - missing // 2))
    return chunk


def model_sample(y, sr, start, length):
    """A model input window, separate from CacophonyModel so it can be cut in
    processes without tensorflow"""
    chunk = clip(y, sr, start, length)
    # peak normalise to [-1, 1] as in training
    chunk = chunk / max(float(np.max(np.abs(chunk))), 1e-6)
    return chunk.astype(np.float32)


def manual_tags(track):
    return [
        t["what"]
        for t in track.get("tags", [])
        if t.get("automatic") is False and not t.get("secondary")
    ]


def signals_from_meta(meta):
    # signal arrays are [start, end, freq_start, freq_end, strength], mass
    # isn't saved but is only summed when merging
    signals = []
    for s in meta.get("signal") or []:
        strength = s[4] if len(s) > 4 else None
        signals.append(Signal(s[0], s[1], s[2], s[3], 0, strength=strength))
    return signals


def track_meta(signal, track_id, duration):
    return {
        "id": track_id,
        "start": round(float(signal.start), 3),
        "end": round(float(signal.end), 3),
        "minFreq": round(float(signal.freq_start), 1),
        "maxFreq": round(float(signal.freq_end), 1),
        "automatic": True,
        "generated_by": GENERATED_BY,
        "tags": [],
        "positions": [
            {
                "x": signal.start / duration,
                "y": signal.freq_start / TOP_FREQ,
                "width": signal.length / duration,
                "height": (signal.freq_end - signal.freq_start) / TOP_FREQ,
            }
        ],
    }


def generated_tracks(meta):
    tracks = meta.get("Tracks") or []
    return bool(tracks) and all(t.get("generated_by") == GENERATED_BY for t in tracks)


def add_signals_and_tracks(meta, y, sr, duration):
    changed = False
    signals = None
    if meta.get("signal_version", 0) < SIGNAL_VERSION:
        end = get_end(y, sr)
        # signal_noise prints every signal, too much with many processes
        with contextlib.redirect_stdout(io.StringIO()):
            signals, _ = signal_noise(y[: int(sr * end)], sr)
        meta["signal"] = [[float(v) for v in s.to_array(decimals=2)] for s in signals]
        meta["noise"] = []
        meta["rec_end"] = float(end)
        meta["signal_version"] = SIGNAL_VERSION
        changed = True

    # manual tracks are never touched, ours are remade when the signals change
    remake = generated_tracks(meta) and (
        signals is not None or meta.get("tracks_version") != SIGNAL_VERSION
    )
    if not meta.get("Tracks") or remake:
        if signals is None:
            signals = signals_from_meta(meta)
        rec_end = meta.get("rec_end", duration)
        tracks = get_tracks_from_signals([s.copy() for s in signals], rec_end)
        tracks.sort(key=lambda s: (s.start, s.freq_start))
        meta["Tracks"] = [track_meta(s, i, duration) for i, s in enumerate(tracks)]
        meta["tracks_version"] = SIGNAL_VERSION
        # new tracks need their rms
        meta.pop("rms_version", None)
        changed = True
        logging.info("Made %s tracks from %s signals", len(tracks), len(signals))
    return changed


def add_rms(meta, y, sr):
    from rmsdata import RMS_VERSION, add_rms_data_to_tracks

    if meta.get("rms_version", 0) >= RMS_VERSION:
        return False
    add_rms_data_to_tracks(y, sr, meta.get("Tracks", []))
    meta["rms_version"] = RMS_VERSION
    return True


def birdnet_week(dt):
    # birdnet geo model uses 48 "weeks", 4 per month
    return (dt.month - 1) * 4 + min(dt.day - 1, 27) // 7 + 1


def location_key(meta):
    loc = meta.get("location")
    if not loc or loc.get("lat") is None or loc.get("lng") is None:
        return None
    # recordings without a location have it as 0, 0, and some have lng the
    # same as lat (both in the Atlantic, where the geo model expects almost
    # none of our birds). Ours are south and east so lat is never lng
    if loc["lat"] == loc["lng"]:
        return None
    week = None
    rec_time = meta.get("recordingDateTime")
    if rec_time:
        week = birdnet_week(datetime.fromisoformat(rec_time.replace("Z", "+00:00")))
    return (round(loc["lat"], 1), round(loc["lng"], 1), week)


def split_name(name):
    # birdnet labels are "Scientific name_Common name"
    if "_" in name:
        return tuple(name.split("_", 1))
    return name, name


# eBird taxonomy, BirdNET names to eBird codes
TAXONOMY = Path(__file__).resolve().parent / "eBird_taxonomy_v2024.csv"


class BirdNet:
    def __init__(self, args):
        import birdnet

        self.args = args
        self.model_id = f"birdnet-{args.birdnet_version}-{args.backend}"
        if args.no_geo:
            self.model_id += "-nogeo"
        logging.info("Loading %s", self.model_id)
        self.model = birdnet.load("acoustic", args.birdnet_version, args.backend)
        self.geo_model = None
        if not args.no_geo:
            self.geo_model = birdnet.load("geo", args.birdnet_version, args.backend)
        self.species_lists = {}
        self.geo_lists = {}
        self.geo_code_lists = {}
        self.taxonomy = None
        if not args.no_geo:
            import birdnetcompare

            self.taxonomy = birdnetcompare.load_taxonomy(TAXONOMY)
        self.session = None
        self.length = args.birdnet_length or self.window_length()
        overlap = args.overlap if args.birdnet_overlap is None else args.birdnet_overlap
        self.stride = self.length - overlap
        logging.info("BirdNET window %ss stride %ss", self.length, self.stride)

    def predict(self, arrays, min_conf, top_k):
        args = self.args
        return self.model.predict_arrays(
            arrays,
            top_k=top_k,
            default_confidence_threshold=min_conf,
            device=args.device,
            n_workers=args.workers,
            batch_size=args.batch_size,
        ).to_structured_array()

    def session_predict(self, arrays):
        """predict_arrays starts and stops birdnet's worker processes on every
        call, so keep one session open for the whole run. If one of its
        processes dies the session can't run again, so start a new one and
        retry once"""
        for attempt in range(2):
            if self.session is None:
                args = self.args
                self.session = self.model.predict_session(
                    top_k=None,
                    default_confidence_threshold=args.min_conf,
                    device=args.device,
                    n_workers=args.workers,
                    batch_size=args.batch_size,
                )
                self.session.__enter__()
            try:
                return self.session.run_arrays(arrays).to_structured_array()
            except Exception:
                logging.exception(
                    "BirdNET session failed on %s inputs, starting a new one",
                    len(arrays),
                )
                self.close()
                if attempt:
                    raise

    def close(self):
        if self.session is not None:
            session, self.session = self.session, None
            try:
                session.__exit__(None, None, None)
            except Exception:
                # a session whose processes died may not close cleanly
                logging.exception("Closing the BirdNET session failed")

    def window_length(self):
        # read the context length off the model's own output segments
        try:
            rows = self.predict([(np.zeros(SR * 10, dtype=np.float32), SR)], 0.0, 1)
            if len(rows):
                return round(float(rows[0]["end_time"] - rows[0]["start_time"]), 3)
        except Exception:
            logging.exception("Could not get BirdNET window length")
        logging.warning("Using 3s BirdNET windows, set --birdnet-length to change")
        return 3.0

    def geo_species(self, key):
        """Every species the geo model expects at the location and week,
        >= --geo-min-conf, as BirdNET names "Scientific_Common", sorted"""
        if key not in self.geo_lists:
            lat, lng, week = key
            geo = self.geo_model.predict(
                lat, lng, week=week, min_confidence=self.args.geo_min_conf
            )
            self.geo_lists[key] = sorted(geo.to_set())
        return self.geo_lists[key]

    def geo_codes(self, key):
        """The eBird codes of the birds the geo model expects at the location
        and week (it has frogs, insects... too, those aren't birds), sorted.
        A few BirdNET names newer or older than the taxonomy have no code, they
        are left out"""
        if key not in self.geo_code_lists:
            import birdnetcompare

            by_code = self.taxonomy[0]
            codes = set()
            missing = 0
            for name in self.geo_species(key):
                scientific, common = split_name(name)
                taxon = birdnetcompare.detection_taxon(
                    {"scientific_name": scientific, "common_name": common},
                    self.taxonomy,
                )
                if taxon is None:
                    continue
                if taxon["code"] in by_code:
                    codes.add(taxon["code"])
                else:
                    missing += 1
            if missing:
                logging.info(
                    "%s geo birds at %s have no eBird code, left out", missing, key
                )
            self.geo_code_lists[key] = sorted(codes)
        return self.geo_code_lists[key]

    def set_geo(self, meta, key):
        """Saves the eBird codes of the birds expected at the recording's
        location and week, so they can be used later e.g. for the cacophony
        model's labels. Done whether or not BirdNET still has to run, returns
        whether it changed"""
        geo = None
        if key is not None and self.geo_model is not None:
            geo = {
                "lat": key[0],
                "lng": key[1],
                "week": key[2],
                "min_conf": self.args.geo_min_conf,
                "species": self.geo_codes(key),
            }
        if meta.get("birdnet_geo") == geo:
            return False
        meta["birdnet_geo"] = geo
        return True

    def species_list(self, key):
        if key is None or self.geo_model is None:
            return None
        if key not in self.species_lists:
            lat, lng, week = key
            # geo model knows some species the acoustic model doesn't
            self.species_lists[key] = set(self.geo_species(key)) & set(
                self.model.species_list
            )
            logging.info(
                "lat %s lng %s week %s: %s species",
                lat,
                lng,
                week,
                len(self.species_lists[key]),
            )
        return self.species_lists[key]

    def done(self, track):
        """BirdNET is done on the track with this model, and with
        --redo-birdnet also with this window spacing and geo setting (tracks
        from before they were saved count as different spacing and with geo)"""
        if track.get("birdnet_model") != self.model_id:
            return False
        if not self.args.redo_birdnet:
            return True
        return track.get("birdnet_stride") == round(self.stride, 3) and bool(
            track.get("birdnet_no_geo")
        ) == bool(self.args.no_geo)

    def add(self, meta, y, sr, duration):
        key = None if self.args.no_geo else location_key(meta)
        changed = False if self.args.no_geo else self.set_geo(meta, key)
        tracks = [t for t in meta.get("Tracks", []) if not self.done(t)]
        if not tracks:
            return changed
        species = self.species_list(key)

        arrays = []
        owners = []
        for track in tracks:
            for start, _ in windows(
                track["start"], track["end"], self.length, self.stride, duration
            ):
                arrays.append((clip(y, sr, start, self.length), sr))
                owners.append((track, start))

        # run unfiltered and apply the geo list here, so windows with no geo
        # species above threshold fall back to the full species list
        rows = self.session_predict(arrays) if arrays else []
        # only marked done once predict has worked
        for track in tracks:
            track["birdnet"] = []
            track["birdnet_model"] = self.model_id
            # longest seconds between window starts, windows are spread evenly
            # so a track's may be closer
            track["birdnet_stride"] = round(self.stride, 3)
            # every species kept, else ones the geo list doesn't expect are
            # dropped from windows where it finds one it does
            track["birdnet_no_geo"] = bool(self.args.no_geo)
        segments = {}
        for row in rows:
            track, w_start = owners[int(row["input"])]
            start = round(w_start + float(row["start_time"]), 2)
            scientific, common = split_name(row["species_name"])
            segments.setdefault((id(track), start), (track, []))[1].append(
                {
                    "start": start,
                    "end": round(w_start + float(row["end_time"]), 2),
                    "scientific_name": scientific,
                    "common_name": common,
                    "confidence": round(float(row["confidence"]), 4),
                    "in_geo": species is None or row["species_name"] in species,
                }
            )
        for track, detections in segments.values():
            in_geo = [d for d in detections if d["in_geo"]]
            detections = in_geo if in_geo else detections
            detections.sort(key=lambda d: -d["confidence"])
            track["birdnet"].extend(detections[: self.args.top_k])
        for track in tracks:
            track["birdnet"].sort(key=lambda d: (d["start"], -d["confidence"]))
        return True


def perch_key(recording_id, track_id, start):
    return (str(recording_id), str(track_id), f"{float(start):.2f}")


class Perch:
    def __init__(self, args):
        from perch_hoplite.zoo import model_configs

        from perchembed import load_shard_rows, shard_paths

        self.out_dir = Path(args.out)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = args.shard_size
        # resume, skip windows already embedded and carry on numbering
        self.done = set()
        shards = shard_paths(self.out_dir)
        for npy in shards:
            for r in load_shard_rows(npy):
                self.done.add(
                    perch_key(r["recording_id"], r["track_id"], r["perch_start"])
                )
        self.next_shard = int(shards[-1].stem) + 1 if shards else 0
        self.total = len(self.done)
        logging.info("%s perch windows already in %s shards", self.total, len(shards))

        logging.info("Loading %s", PERCH_MODEL)
        self.model = model_configs.load_model_by_name(PERCH_MODEL)
        self.sr = int(getattr(self.model, "sample_rate", 32000))
        self.length = float(getattr(self.model, "window_size_s", 5.0))
        self.stride = self.length - args.overlap
        logging.info(
            "Perch window %ss at %sHz stride %ss", self.length, self.sr, self.stride
        )
        self.embeddings = []
        self.rows = []

    def embed(self, y, start):
        chunk = clip(y, self.sr, start, self.length)
        embeddings = np.asarray(self.model.embed(chunk).embeddings, dtype=np.float32)
        # one window gives a single frame, average anything else down
        return embeddings.reshape(-1, embeddings.shape[-1]).mean(axis=0)

    def add(self, txt, meta, y, sr, duration):
        y_perch = None
        recording_id = meta.get("id")
        for track in meta.get("Tracks", []):
            for start, end in windows(
                track["start"], track["end"], self.length, self.stride, duration
            ):
                key = perch_key(recording_id, track.get("id"), round(start, 2))
                if key in self.done:
                    continue
                if y_perch is None:
                    y_perch = librosa.resample(y, orig_sr=sr, target_sr=self.sr)
                self.embeddings.append(self.embed(y_perch, start))
                self.rows.append(
                    {
                        "index": self.total,
                        "file": str(txt),
                        "recording_id": recording_id,
                        "track_id": track.get("id"),
                        "manual_tags": ";".join(manual_tags(track)),
                        "track_start": track.get("start"),
                        "track_end": track.get("end"),
                        "perch_start": round(start, 2),
                        "perch_end": round(end, 2),
                        "perch_model": PERCH_MODEL,
                    }
                )
                self.done.add(key)
                self.total += 1
        # checked per recording so a recording is never split across shards
        if len(self.rows) >= self.shard_size:
            self.save()

    def save(self):
        if not self.rows:
            return
        # temp names then rename so a crash never leaves a partial shard, the
        # csv is written last as that is what marks a shard complete
        npy = self.out_dir / f"{self.next_shard:05d}.npy"
        tmp_npy = npy.with_name(npy.stem + ".tmp.npy")
        np.save(tmp_npy, np.stack(self.embeddings))
        tmp_npy.replace(npy)
        tmp_csv = npy.with_name(npy.stem + ".tmp.csv")
        with open(tmp_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=PERCH_FIELDNAMES)
            writer.writeheader()
            writer.writerows(self.rows)
        tmp_csv.replace(npy.with_suffix(".csv"))
        logging.info("Saved shard %s with %s embeddings", npy, len(self.rows))
        self.next_shard += 1
        self.embeddings, self.rows = [], []


class CacophonyModel:
    def __init__(self, args):
        import tensorflow as tf

        # custom layers in the saved model, MagTransform is the one audiomodel.py
        # trains with. Passed explicitly as maglayers registers another class
        # under the same name, which doesn't load
        import badwinner2
        import mellayer  # noqa: F401

        model_file = Path(args.model).expanduser()
        model_dir = model_file.parent
        with open(model_dir / "metadata.txt") as f:
            # model_name is set at the top of the file, a later model_name from
            # training is the architecture, so the first of a duplicate key wins
            model_meta = json.load(
                f,
                object_pairs_hook=lambda pairs: {k: v for k, v in reversed(pairs)},
            )
        self.model_meta = model_meta
        self.labels = model_meta["ebird_labels"]
        self.model_name = model_meta.get("model_name") or model_file.stem
        self.weights = args.weights
        logging.info("Loading %s with %s", model_file, self.weights)
        mag_transform = badwinner2.MagTransform
        self.model = tf.keras.models.load_model(
            str(model_file),
            compile=False,
            custom_objects={
                "MyLayers>MagTransform": mag_transform,
                "MagTransform": mag_transform,
            },
        )
        self.model.load_weights(model_dir / self.weights)
        self.model.trainable = False
        self.model.summary()
        # the model makes its own mel from raw audio, so its input size is the
        # context length
        input_shape = self.model.input_shape
        if len(input_shape) != 2:
            raise ValueError(
                f"Expected a raw audio input [batch, samples], model has {input_shape}"
            )
        self.length = input_shape[1] / SR
        self.stride = model_meta.get("segment_stride", 1)
        outputs = self.model.output_shape[-1]
        if outputs != len(self.labels):
            raise ValueError(
                f"Model has {outputs} outputs but {len(self.labels)} ebird_labels"
            )
        self.batch_size = args.batch_size
        logging.info(
            "%s window %ss stride %ss, %s labels",
            self.model_name,
            self.length,
            self.stride,
            len(self.labels),
        )

    def sample(self, y, sr, start):
        return model_sample(y, sr, start, self.length)

    def embedding_model(self):
        """The model with three outputs, the pooled embedding before the
        classifier, the logits and the probabilities, so one pass gives all"""
        import tensorflow as tf

        pools = [
            l
            for l in self.model.layers
            if isinstance(l, tf.keras.layers.GlobalAveragePooling2D)
        ]
        if not pools:
            raise ValueError("No GlobalAveragePooling2D layer to embed from")
        names = [l.name for l in self.model.layers]
        # model.output is a list for models built with outputs=[birds], which
        # would nest the probabilities and give them a leading dim, so take the
        # tensor. "predictions" is the linear layer before the sigmoid
        probs = self.model.outputs[0]
        logits = (
            self.model.get_layer("predictions").output
            if "predictions" in names
            else probs
        )
        return tf.keras.Model(self.model.input, [pools[-1].output, logits, probs])

    def done(self, track):
        return any(
            r.get("model_name") == self.model_name and r.get("weights") == self.weights
            for r in track.get("cacophony-model", [])
        )

    def add(self, meta, y, sr, duration, overwrite):
        tracks = [t for t in meta.get("Tracks", []) if overwrite or not self.done(t)]
        if not tracks:
            return False
        samples = []
        owners = []
        for track in tracks:
            for start, end in windows(
                track["start"], track["end"], self.length, self.stride, duration
            ):
                samples.append(self.sample(y, sr, start))
                owners.append((track, start, end))
        predictions = self.model.predict(
            np.stack(samples), batch_size=self.batch_size, verbose=0
        )
        results = {}
        for (track, start, end), p in zip(owners, predictions):
            result = results.get(id(track))
            if result is None:
                result = {
                    "model_name": self.model_name,
                    "weights": self.weights,
                    "windows": [],
                }
                results[id(track)] = result
                if overwrite:
                    # drop every earlier result, e.g. ones from older runs
                    track["cacophony-model"] = [result]
                else:
                    # replace an older result of this model, keep other models
                    track["cacophony-model"] = [
                        r
                        for r in track.get("cacophony-model", [])
                        if r.get("model_name") != self.model_name
                    ] + [result]
            result["windows"].append(
                {
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "scores": {
                        label: round(float(s), 4) for label, s in zip(self.labels, p)
                    },
                }
            )
        return True


def setup_gpu(tf_cpu=False, tf_gpu_memory=None, tf_gpu=None):
    """Called before any tensorflow model is loaded, as tensorflow's devices
    can't be changed once it has used them"""
    try:
        import tensorflow as tf

        if tf_cpu:
            # only hides the gpus from tensorflow (cacophony model, perch),
            # BirdNET's pytorch still sees them, unlike CUDA_VISIBLE_DEVICES
            tf.config.set_visible_devices([], "GPU")
            logging.info("TensorFlow models on the CPU")
            return
        gpus = tf.config.list_physical_devices("GPU")
        if tf_gpu is not None:
            # only this gpu, so BirdNET can have the others to itself
            gpus = [gpus[tf_gpu]]
            tf.config.set_visible_devices(gpus, "GPU")
            logging.info("TensorFlow models on %s", gpus[0].name)
        # tf takes all gpu memory by default, leave some for birdnet and perch.
        # Growing alone isn't enough, it grows while compiling the model (to
        # over 5GB) and never gives it back, so BirdNET's workers ran out
        for gpu in gpus:
            if tf_gpu_memory:
                tf.config.set_logical_device_configuration(
                    gpu,
                    [tf.config.LogicalDeviceConfiguration(memory_limit=tf_gpu_memory)],
                )
                logging.info("TensorFlow limited to %sMB of GPU memory", tf_gpu_memory)
            else:
                tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        logging.exception("Could not set up tensorflow's gpus")


def process(audio, args, birdnet, perch, cacophony):
    txt = audio.with_suffix(".txt")
    if txt.exists():
        try:
            with open(txt) as f:
                meta = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            logging.error("Could not read %s, skipping", txt)
            return
        if not isinstance(meta, dict):
            logging.error("%s isn't a metadata object, skipping", txt)
            return
        changed = False
    else:
        meta = {"id": audio.stem}
        changed = True

    # skip long recordings before loading them when the metadata knows the
    # duration (e.g. xenodownloader's), making their tracks takes hours
    if args.max_duration and (meta.get("duration") or 0) > args.max_duration:
        logging.info(
            "Skipping %s, %ss is over --max-duration", audio, meta["duration"]
        )
        return

    try:
        y, sr = load_recording(audio)
    except Exception:
        logging.exception("Could not load %s", audio)
        return
    duration = len(y) / sr
    if args.max_duration and duration > args.max_duration:
        logging.info("Skipping %s, %ss is over --max-duration", audio, round(duration))
        return
    if meta.get("duration") is None:
        meta["duration"] = round(duration, 3)
        changed = True
    if meta.get("file") != str(audio):
        meta["file"] = str(audio)
        changed = True

    try:
        changed |= add_signals_and_tracks(meta, y, sr, duration)
        changed |= add_rms(meta, y, sr)
        # a model failing on a file doesn't stop the others, it isn't marked
        # done so is retried on the next run
        if birdnet is not None:
            try:
                changed |= birdnet.add(meta, y, sr, duration)
            except Exception:
                logging.exception("BirdNET failed on %s", audio)
        if cacophony is not None:
            try:
                changed |= cacophony.add(meta, y, sr, duration, args.overwrite)
            except Exception:
                logging.exception("Cacophony model failed on %s", audio)
    finally:
        # save whatever was done, even if a later step failed
        if changed:
            write_meta(txt, meta)
            logging.info("Updated %s", txt)
    if perch is not None:
        perch.add(txt, meta, y, sr, duration)


def init_worker():
    # spawned workers don't run the __main__ block, so log the same way
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def process_no_models(audio, args):
    try:
        process(audio, args, None, None, None)
    except Exception:
        logging.exception("Failed on %s", audio)


def signal_and_rms_only(args):
    """With no models only the cpu steps (signal, tracks, rms) run, so
    recordings are done --processes at a time. Each still loads its audio once
    for all the steps"""
    files = find_audio(args.dir)
    processes = max(1, args.processes or 1)
    logging.info(
        "%s recordings in %s, signal and rms only on %s processes",
        len(files),
        args.dir,
        processes,
    )
    work = functools.partial(process_no_models, args=args)
    with multiprocessing.Pool(processes, initializer=init_worker) as pool:
        for i, _ in enumerate(pool.imap_unordered(work, files, chunksize=8)):
            if (i + 1) % 100 == 0:
                logging.info("Done %s / %s", i + 1, len(files))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dir", help="Directory to search for recordings")
    parser.add_argument(
        "--out", default="perch-embeddings", help="Directory for perch shards"
    )
    parser.add_argument(
        "--model",
        default="~/cacophony/audio-model/spectv10/spectv10NoMixKokakoFine/spectv10NoMixKokakoFine.keras",
        help="Cacophony .keras model file, metadata.txt and --weights are read from its directory",
    )
    parser.add_argument("--weights", default="val_pr_auc.weights.h5")
    parser.add_argument(
        "--overlap",
        type=float,
        default=1.0,
        help="Seconds of overlap between birdnet and perch windows on long tracks",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redo the cacophony model on every track, removing all earlier "
        "cacophony-model results. Other steps are only ever done if missing",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=600,
        help="Skip recordings longer than this many seconds, default "
        "%(default)s, as track making is very slow on long recordings (hours "
        "for 30 minutes). 0 for no limit",
    )
    parser.add_argument(
        "--birdnet-overlap",
        type=float,
        help="Seconds of overlap between BirdNET windows, default --overlap. "
        "e.g. 2 with 3s windows starts one at most every 1s",
    )
    parser.add_argument(
        "--redo-birdnet",
        action="store_true",
        help="Redo BirdNET on tracks done with a different window spacing "
        "(--birdnet-overlap) or geo setting (--no-geo), replacing their "
        "earlier BirdNET results",
    )
    parser.add_argument("--no-birdnet", action="store_true")
    parser.add_argument("--no-perch", action="store_true")
    parser.add_argument("--no-cacophony", action="store_true")
    parser.add_argument("--birdnet-version", default="3.0", choices=["2.4", "3.0"])
    parser.add_argument("--backend", default="pt")
    parser.add_argument(
        "--device",
        default="GPU",
        help="BirdNET device, CPU or GPU (the first, GPU:N for another if the "
        "installed birdnet supports it). See --tf-gpu to keep them apart",
    )
    parser.add_argument(
        "--tf-cpu",
        action="store_true",
        help="Run the TensorFlow models (cacophony, perch) on the CPU, BirdNET "
        "still uses --device",
    )
    parser.add_argument(
        "--tf-gpu",
        type=int,
        help="Index of the only GPU the TensorFlow models (cacophony, perch) "
        "use, e.g. 1 to leave the first to BirdNET. Default all",
    )
    parser.add_argument(
        "--tf-gpu-memory",
        type=int,
        default=2048,
        help="MB of GPU memory the TensorFlow models may use, the rest is left "
        "for BirdNET's workers (about 1.1GB each). 0 to let it grow instead",
    )
    parser.add_argument(
        "--birdnet-length",
        type=float,
        help="BirdNET window seconds, read from the model by default",
    )
    parser.add_argument("--no-geo", action="store_true")
    parser.add_argument("--min-conf", type=float, default=0.1)
    parser.add_argument("--geo-min-conf", type=float, default=0.03)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4, help="BirdNET workers")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument(
        "--processes",
        type=int,
        default=os.cpu_count(),
        help="Recordings done in parallel when no model runs (--no-birdnet "
        "--no-perch --no-cacophony), signal and rms are cpu only. Default all cpus",
    )
    args = parser.parse_args()
    if args.birdnet_version == "2.4" and args.backend not in ("tf", "pb"):
        args.backend = "tf"

    if args.no_birdnet and args.no_perch and args.no_cacophony:
        signal_and_rms_only(args)
        return

    setup_gpu(args.tf_cpu, args.tf_gpu_memory, args.tf_gpu)
    # each model is loaded once for the whole directory
    cacophony = None if args.no_cacophony else CacophonyModel(args)
    birdnet = None if args.no_birdnet else BirdNet(args)
    perch = None if args.no_perch else Perch(args)

    files = find_audio(args.dir)
    logging.info("%s recordings in %s", len(files), args.dir)
    try:
        for i, audio in enumerate(files):
            try:
                process(audio, args, birdnet, perch, cacophony)
            except Exception:
                logging.exception("Failed on %s", audio)
            if (i + 1) % 100 == 0:
                logging.info("Done %s / %s", i + 1, len(files))
    finally:
        # also save on ctrl-c or an error so the run can be resumed
        if perch is not None:
            perch.save()
        if birdnet is not None:
            birdnet.close()


if __name__ == "__main__":
    # birdnet runs in worker processes, forked ones can't use the gpu once
    # tensorflow has initialised cuda in this process ("CUDA error:
    # initialization error"). Newer birdnet defaults to spawn, older forks
    multiprocessing.set_start_method("spawn", force=True)
    # m4a falls back to audioread which warns on every file
    warnings.filterwarnings("ignore", message="PySoundFile failed")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
