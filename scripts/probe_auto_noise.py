"""Score the auto noise samples with a saved probe, to see how many have an
insect or a bird in them.

Reads the samples csv from build_auto_noise.py --samples-csv (works with
--dry-run), cuts each sample's window from its recording, embeds it with the
model the probe was trained on (the same embedding as cacophonyembed.py) and
scores it with the probe (perchembed.py --save-probe, e.g.
cacophony-embeddings/<model>/probe-combined.joblib). The model's own scores
are kept too.

Writes --out, a row per sample with the probe's insect, noise and top bird
scores and the model's, and every probe score (probe_scores, as perchembed
--analyse writes it), and --out with .npz holding every probe score and the
embeddings of each sample, then prints how many samples are over each
threshold.

python3 scripts/probe_auto_noise.py auto-noise-samples.csv \\
    --model train/checkpoints/spectv12AutoNoiseCleanConfirmed/spectv12AutoNoiseCleanConfirmed.keras \\
    --probe cacophony-embeddings/spectv12AutoNoiseCleanConfirmed/probe-combined.joblib \\
    --out auto-noise-probe.csv
"""

import argparse
import csv
import logging
import multiprocessing
import sys
import traceback
import warnings
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from addtracks import CacophonyModel, load_recording, model_sample, setup_gpu  # noqa: E402

# probe / model classes that aren't birds. The probe's unidentified (tracks
# tagged unidentified) wins on most noise, it isn't a bird
NOT_BIRDS = {
    "animal",
    "brushtail possum",
    "unidentified",
    "weta",
    "cat",
    "dog",
    "false-positive",
    "frog",
    "human",
    "insect",
    "mammal",
    "noise",
    "other",
    "possum",
    "rain",
    "sheep",
    "static",
    "vehicle",
    "water",
    "wind",
}
THRESHOLDS = [0.1, 0.15, 0.2, 0.3, 0.5]
# classes counted as insect, the highest of them is the insect score
# not weta, the weta tags it was trained on are unreliable (it flags 12% of
# auto noise on its own), so it counts as neither insect nor bird
INSECTS = {"insect"}


def init_worker():
    warnings.filterwarnings("ignore", message="PySoundFile failed")
    warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")


def load_windows(audio, starts, length):
    """Runs in a worker, the model windows of one recording"""
    try:
        y, sr = load_recording(audio)
        return np.stack([model_sample(y, sr, s, length) for s in starts]), None
    except Exception:
        return None, traceback.format_exc()


def top_bird(scores, classes):
    birds = [(c, s) for c, s in zip(classes, scores) if c not in NOT_BIRDS]
    return max(birds, key=lambda b: b[1]) if birds else ("", 0.0)


def summary(rows):
    print(f"\n{len(rows)} auto noise samples")
    checks = [
        ("probe insect", lambda r: r["probe_insect"]),
        ("probe any bird", lambda r: r["probe_bird_score"]),
        ("probe insect or bird", lambda r: max(r["probe_insect"], r["probe_bird_score"])),
        ("model insect", lambda r: r["model_insect"]),
        ("model any bird", lambda r: r["model_bird_score"]),
    ]
    print(f"{'':24}" + "".join(f"{'>= ' + str(t):>12}" for t in THRESHOLDS))
    for name, fn in checks:
        print(
            f"{name:24}"
            + "".join(
                f"{sum(fn(r) >= t for r in rows):>6} {100 * sum(fn(r) >= t for r in rows) / max(len(rows), 1):4.1f}%"
                for t in THRESHOLDS
            )
        )
    for split in sorted({r["split"] for r in rows}):
        part = [r for r in rows if r["split"] == split]
        print(
            f"  {split}: {len(part)} samples, probe insect >= 0.15 "
            f"{sum(r['probe_insect'] >= 0.15 for r in part)}, probe bird >= 0.2 "
            f"{sum(r['probe_bird_score'] >= 0.2 for r in part)}, either "
            f"{sum(r['probe_insect'] >= 0.15 or r['probe_bird_score'] >= 0.2 for r in part)}"
        )
    labels = defaultdict(int)
    for r in rows:
        if r["probe_bird_score"] >= 0.2:
            labels[r["probe_bird"]] += 1
    if labels:
        print("\nprobe top bird >= 0.2: " + ", ".join(
            f"{k} {v}" for k, v in sorted(labels.items(), key=lambda kv: -kv[1])[:15]
        ))
    # the planned rule: drop a sample if the probe scores a bird or insect
    # above noise, give the rest soft bird / insect labels when over 0.2 / 0.15
    drop = [
        r for r in rows
        if r["probe_bird_score"] > r["probe_noise"] or r["probe_insect"] > r["probe_noise"]
    ]
    drop_ids = {id(r) for r in drop}
    rest = [r for r in rows if id(r) not in drop_ids]
    soft_bird = sum(r["probe_bird_score"] >= 0.2 for r in rest)
    soft_insect = sum(r["probe_insect"] >= 0.15 for r in rest)
    print(
        f"\nbird or insect > probe noise, dropped: {len(drop)}"
        f" ({100 * len(drop) / max(len(rows), 1):.1f}%), kept {len(rest)},"
        f" of those soft bird (>= 0.2) {soft_bird}, soft insect (>= 0.15) {soft_insect}"
    )
    agree = sum(
        r["probe_insect"] >= 0.3 and r["model_insect"] >= 0.3 for r in rows
    )
    print(f"probe and model insect both >= 0.3: {agree}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("samples", help="build_auto_noise.py --samples-csv output")
    p.add_argument("--model", required=True, help="the .keras the probe's embeddings came from")
    p.add_argument("--weights", default="val_pr_auc.weights.h5")
    p.add_argument("--probe", required=True, help="perchembed.py --save-probe joblib")
    p.add_argument("--out", default="auto-noise-probe.csv")
    p.add_argument("--split", nargs="*", help="Only these splits e.g. train")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()

    import joblib

    with open(a.samples) as fh:
        samples = [r for r in csv.DictReader(fh) if not a.split or r["split"] in a.split]
    by_audio = defaultdict(list)
    for r in samples:
        by_audio[r["audio"]].append(r)
    logging.info("%s samples from %s recordings", len(samples), len(by_audio))

    saved = joblib.load(a.probe)
    probe, classes = saved["model"], list(saved["classes"])
    insect_i = [i for i, c in enumerate(classes) if c in INSECTS]
    noise_i = classes.index("noise") if "noise" in classes else None
    # every probe score per sample, so other rules can be tried without
    # embedding again
    all_probs, all_keys, all_emb = [], [], []

    setup_gpu()
    model = CacophonyModel(a)
    embed_model = model.embedding_model()
    m_insect = model.labels.index("insect") if "insect" in model.labels else None
    m_noise = model.labels.index("noise") if "noise" in model.labels else None

    out_rows = []
    pool = multiprocessing.get_context("spawn").Pool(a.workers, initializer=init_worker)
    jobs = iter(by_audio.items())
    pending = deque()
    try:
        while True:
            while len(pending) < a.workers * 2:
                job = next(jobs, None)
                if job is None:
                    break
                audio, rows = job
                starts = [float(r["start"]) for r in rows]
                pending.append(
                    (rows, pool.apply_async(load_windows, (audio, starts, model.length)))
                )
            if not pending:
                break
            rows, result = pending.popleft()
            x, error = result.get()
            if x is None:
                logging.info("Could not load %s: %s", rows[0]["audio"], error)
                continue
            emb, _, probs = embed_model.predict(x, batch_size=a.batch_size, verbose=0)
            emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
            pprobs = probe.predict_proba(emb)
            all_probs.append(pprobs.astype(np.float16))
            all_emb.append(emb.astype(np.float16))
            all_keys.extend((r["split"], r["recording_id"], r["start"]) for r in rows)
            for r, pp, mp in zip(rows, pprobs, probs):
                pb, pbs = top_bird(pp, classes)
                mb, mbs = top_bird(mp, model.labels)
                out_rows.append(
                    dict(
                        r,
                        probe_insect=float(max(pp[i] for i in insect_i)) if insect_i else 0.0,
                        probe_noise=float(pp[noise_i]) if noise_i is not None else 0.0,
                        probe_bird=pb,
                        probe_bird_score=float(pbs),
                        model_insect=float(mp[m_insect]) if m_insect is not None else 0.0,
                        model_noise=float(mp[m_noise]) if m_noise is not None else 0.0,
                        model_bird=mb,
                        model_bird_score=float(mbs),
                        # every class, the same format as perchembed --analyse
                        probe_scores=";".join(
                            f"{label}:{p:.3f}" for label, p in zip(classes, pp)
                        ),
                    )
                )
            if len(out_rows) % 2000 < len(rows):
                logging.info("%s of %s samples", len(out_rows), len(samples))
    finally:
        pool.terminate()

    if out_rows:
        with open(a.out, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
            writer.writeheader()
            for r in out_rows:
                writer.writerow(
                    {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
                )
        print("Wrote", a.out)
        npz = Path(a.out).with_suffix(".npz")
        # the (normalised) embeddings too, about 1 GB per 350k samples, so a
        # different probe or rule needs no embedding
        np.savez_compressed(
            npz,
            probs=np.concatenate(all_probs),
            embeddings=np.concatenate(all_emb),
            classes=np.array(classes),
            keys=np.array(all_keys),
        )
        print("Wrote every probe score to", npz)
    summary(out_rows)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="PySoundFile failed")
    warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
