# How the tier1 tracks are created

Tier1 clips are tagged by people with the birds in them, but not with when each bird calls. This process uses BirdNET and the cacophony model to work out where in the clip each tagged bird is, and makes a 3s track there for training.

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

`tier1_hinted_train.sh` runs the whole process, then trains and compares models on the result. Step 1 is optional:

```bash
# reuse the predictions already saved in the metadata (steps 2 to 7)
./tier1_hinted_train.sh

# add a model's predictions first (steps 1 to 7), needed when the cacophony model has changed
./tier1_hinted_train.sh --add-predictions <model name>
```

The model name is its folder in `train/checkpoints`. Its predictions replace any earlier cacophony model's, and its tuned thresholds are used in step 4. Without the option, the script uses the thresholds of the model set as `MODEL` at the top, so that should be the model whose predictions are saved.

Steps 2 to 6 are `scripts/auto_tagger.py --hinted`.
