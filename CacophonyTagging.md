# How the cacophony datasets are created

Cacophony recordings have tracks: sections of audio, some tagged by people and some only by automatic models. Four sets of training data are made from them:

| Dataset | Made from | Used as |
|---|---|---|
| Main | Tracks tagged by people | Birds and other sounds to learn |
| Noise | Tracks people tagged as noise | Background mixed into training audio |
| Auto noise | Tracks only automatic models tagged, as noise | More background noise |
| Auto tags | Tracks nobody tagged, where BirdNET and our model agree on a bird | Extra bird examples, training only |

All the audio samples are 3s long.

## Main dataset

1. **Score the tagged tracks.** A cacophony model turns each tagged track into 3s windows, overlapping by 1s. A small classifier (the "probe"), trained on these and the tier1 windows, scores how much each window sounds like each bird. Each window is scored by a probe that wasn't trained on it (`embed_analyse.sh`).

2. **Tighten the tracks to where the bird is.** Each tag on a track is judged separately.
    - Tracks with two or more windows keep a tag only over the windows where the probe scores it at least 0.4.
    - Tracks with one window keep the tag, unless the probe knows that bird well and scores it 0.1 or less.
    - Tags are kept whole if the probe can't judge them: birds it wasn't trained on or has too few examples of (`comred` and `nezpig2`). So are all tags from the trusted recorder `ninp12`.
    - Overlapping tracks of the same bird are merged, and a track with no tags left is dropped.
    - The results are saved as `confirmed-tracks`. The original tracks aren't changed.

3. **Cut the tracks into samples.** Quiet padding is trimmed from the ends of bird tracks, then up to 4 main samples are taken from each track. A sample also gets the labels of other tracks that overlap it enough.

4. **Remove doubtful bird samples.** BirdNET, the signal strength and Perch (a separate bird sound model) are compared. A sample is removed if most of it is in windows where either:
    - BirdNET hears no bird, there is no clear signal, and Perch doubts the tag or has no result.
    - BirdNET hears something unrelated to the tag, and Perch strongly doubts the tag and is confident it's something else.

    BirdNET's windows line up with each track, and one is centred on a track shorter than 3s (`addtracks.py`). Results for the whole recording are only used if a track has none.

    Frog and weta tags are checked with signal strength and Perch only, as BirdNET can't confirm them.

5. **Split into train, validation and test.**
    - The last build's split is reused, so its recordings stay in the same set.
    - New recordings join the set their site is already in. New sites are split randomly, aiming for about 15% validation and 5% test for each label.

## Noise dataset

This is made in the same build as the main dataset.

1. **Take the samples whose only labels are noise**, such as wind, rain or static.
2. **Drop any where BirdNET hears a bird** with a confidence of at least 0.5.
3. **Save the rest separately**, in the same train, validation and test sets as their recordings.

## Auto noise dataset

This adds noise from tracks nobody has tagged, including a separate download of noise recordings.

1. **Find tracks that are only automatically tagged as noise.** The combined automatic tag (`Master`) must say noise, and no automatic model may say morepork.
2. **Drop anything near another sound.** Neither the track nor the sample can overlap a track that isn't noise, such as a bird, a person or an untagged track.
3. **Drop samples where BirdNET hears any animal**, even at a confidence of only 0.05. Recordings without BirdNET results are skipped.
4. **Keep one random sample per recording**, so a few noisy recordings don't dominate.
5. **Follow the main dataset's split**, so noise from a validation or test site never gets into training. Recordings from the Summit Road recorder always go to test.

It is rebuilt each time. Set `SKIP_REBUILD_AUTO_NOISE=1` to keep the last one, for example when no recordings have been added. It is still rebuilt if there is no previous split or no auto noise yet.

## Auto tags dataset

This finds birds in tracks nobody has tagged.

1. **Run both models over every track.** BirdNET and the cacophony model are run in 3s windows with a stride of at most 1s. BirdNET isn't limited to birds expected at the location, because that list misses some birds, such as Norfolk Island's own species.

2. **Skip tracks people have tagged.** Those are already used in the main dataset.

3. **Find windows where both models agree.** BirdNET must score the bird at least 0.5, and the cacophony model must reach its tuned threshold for that bird in a window covering at least half of the same audio.
    - Some BirdNET species count as a match for a related bird of ours, such as Eurasian Bittern for Australasian Bittern.
    - Birds in `BIRDNET_ONLY` in `scripts/auto_tagger.py` (only kererū, `nezpig2`, for now) need only BirdNET's 0.5 while the cacophony model has no label for them. Once it has one, both must agree.

4. **Make a new 3s track for each of those windows.**
    - The birds both models agree on are its main tags.
    - Any other bird BirdNET scores at least 0.5 is added as a secondary tag. The cacophony model doesn't agree on these birds (if it did, they would be main tags), so training treats them as soft labels: the model is neither rewarded nor penalised for predicting them.

5. **Build the dataset from only the new tracks.** If a new track overlaps one people tagged, its sample can get that track's labels too.

6. **Use it for training only.** Recordings in the main dataset's validation or test sets are left out. So are recordings that aren't in the main split but come from a site in validation or test.

### Example

Nobody has tagged a 5s track. For tūī, BirdNET and the cacophony model agree at 1–4s, but at 2–5s only the cacophony model finds it. BirdNET also hears a bellbird at 1–4s with a score of 0.6, but the cacophony model doesn't.

The result is one new track at 1–4s, with tūī as its main tag and bellbird as a secondary tag. Tūī is trained as present. Bellbird is a soft label, so the model isn't told either way.

## Running it

```bash
# score the tracks with a model (main dataset, step 1)
./embed_analyse.sh <model .keras>

# main, noise and auto noise datasets
./confirmed_build.sh <model .keras>

# auto tags dataset
./cacophony_auto_build.sh
```

- Run them in this order. The auto tags dataset uses the main dataset's split, so rebuild it if that split changes.
- `embed_analyse.sh` and `confirmed_build.sh` also process the tier1 data, which this page doesn't cover. See [Tier1Tagging.md](Tier1Tagging.md) for how tier1 tracks are made from hints.
- `confirmed_build.sh` edits the recordings' metadata, so back it up first. `WRITE_DRY_RUN=1` stops after counting what would be written.
- `confirmed_build.sh` also needs Perch results. See [README.md](README.md) for the commands to run on new recordings.
- `cacophony_auto_build.sh` has its model and paths written into it, and reuses that model's saved predictions if they were made with its `val_pr_auc` weights. To add a different model's predictions, use `cacophony_auto_tag.sh`. It limits BirdNET to birds expected at each location, unlike the process above.
