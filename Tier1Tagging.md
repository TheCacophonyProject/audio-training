# How the tier1 tracks are created

Tier1 clips are tagged by people with the birds in them, but not with when each bird calls. This process uses BirdNET and the cacophony model to work out where in the clip each tagged bird is, and makes a 3s track there for training.

Each clip first needs a metadata `.txt` file with the birds people tagged in it. For new clips, `scripts/tier1meta.py` makes these from each folder's CSV, and works out the site, recorder and original recording from the file name. Clips that already have labelled metadata keep their tracks and tags.

```bash
python3 scripts/tier1meta.py /data2/audio-training/tier1
```

1. **Run both models over the clips.** The latest cacophony model and BirdNET are run over each clip in 3s windows with a 1s stride, saving every window's scores to the clip's metadata (`addtracks.py`).

2. **Use people's tags as hints.** Each clip has a primary bird and sometimes secondary birds. Only these birds are looked for; anything else the models hear is ignored.

3. **Find each bird's best window.**
    - This is the window where BirdNET scores the bird highest.
    - If BirdNET never detects the bird in the clip, use the window where the cacophony model scores it highest.
    - There is no minimum score for the best window, because a person has already said the bird is there.

4. **Add any other windows the bird is clearly in.** These are windows where BirdNET scores it at least 0.5, or the cacophony model reaches its tuned threshold for that bird.

5. **Make a new 3s track for each chosen window.**
    - Birds found in the same window share a track.
    - Each tag records which model found the bird there: `birdnet`, `cacophony` or `both`.

6. **Handle birds that can't be placed.**
    - Birds in `PROBE_FALLBACK` in `scripts/auto_tagger.py` (only kererū, `nezpig2`, for now) use the window the probe chose, if it scored at least 0.4. It is read from the clip's `confirmed-tracks`, which `confirmed_build.sh` writes. These tags are marked `probe`.
    - A secondary bird neither model finds is added to the primary bird's best track as an unconfirmed "soft" tag, which is never used as a training label.
    - If no primary bird can be placed, the clip gets no new tracks.

7. **Build the dataset from only the new tracks** (`build.py`).
    - The original clip-length tracks are marked `tier1` and skipped.
    - The previous tier1 build's train/validation/test split is reused, so recordings already in it stay in the same set and results are easier to compare.
    - Recordings that weren't in that build are split randomly between the three sets, keeping recordings from the same site together.

## Example

A 5s clip is tagged tūī (primary) and bellbird (secondary).

- BirdNET scores tūī highest at 1–4s, and also gives it 0.7 at 2–5s.
- BirdNET never detects bellbird, but the cacophony model scores it highest at 2–5s.

The result is two tracks:

| Track | Birds |
|---|---|
| 1–4s | tūī |
| 2–5s | tūī, bellbird |

## Running it

`tier1_data.sh` runs the whole process and builds the dataset:

```bash
./tier1_data.sh
```

- `BASE=<model name> ./tier1_data.sh` uses another cacophony model. The name is its folder in `train/checkpoints`. Its predictions replace any earlier cacophony model's, and its tuned thresholds are used in step 4.
- `--skip-metadata` leaves out making metadata for new clips.
- `--skip-predictions` leaves out step 1 and reuses the predictions already saved. These must be from the `BASE` model, as its thresholds are used. New clips have no predictions, so they aren't used.

Steps 2 to 6 are `scripts/auto_tagger.py --hinted`.

`tier1_hinted_train.sh` was a one off to compare models. It does the same steps, except for making the metadata, then trains two models on the result and compares them.
