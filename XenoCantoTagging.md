# How the xeno-canto dataset is created

Xeno-canto is a public library of bird recordings from around the world. Each recording says which species it's of, but not when that bird calls. BirdNET and the cacophony model are used to find where it is, and to pick up other birds in the background.

The dataset adds training examples of birds we have few recordings of. It is only used for training: validation and test stay our own recordings.

- **Window:** a 3s section of audio that BirdNET or the cacophony model scored.
- **Sample:** a 3s section of a track, with its labels, that a model trains on.

## Steps

1. **Download the recordings.** Each bird has its own folder, named with our label for it, such as `yellow2` for yellowhammer. New Zealand recordings are downloaded first, then the rest of the world. By default, low quality recordings, imitations and recordings made using playback are skipped.

2. **Find tracks in each recording.** Tracks are made automatically around sounds that stand out from the background. Recordings longer than 10 minutes are skipped.

3. **Run both models over the tracks.** BirdNET and the cacophony model are run in 3s windows with a stride of at most 1s, saving their results to the recording's metadata. BirdNET isn't limited to birds expected at the location, because that can hide the related species it gives for some of our birds (see below step 6).

4. **Tag each track with the recording's own bird, if either model finds it.**
    - BirdNET must score it at least 0.5, or the cacophony model must reach its tuned threshold for that bird.
    - If neither finds it, the track is tagged with any other birds that both models find.
    - If there are none of those either, the track gets no tags and isn't used.

5. **Shorten each track to where its bird was found.** For example, a track at 10–16s whose bird is only found at 10–13s becomes 10–13s.

6. **Put background birds on their own 3s tracks.** Any other bird BirdNET scores at least 0.5 gets a new track of exactly that window.
    - If the original track's main bird was found there too, it's the new track's main tag and the background bird is a secondary tag.
    - If it wasn't, a background bird that both models find in that window becomes the main tag.
    - A background bird only BirdNET finds is a "soft" label: training ignores that bird for the sample, so it counts as neither there nor missing. A track with only soft labels isn't used.

BirdNET doesn't know some of our birds and gives a related species instead, such as Eurasian Bittern for Australasian Bittern, or Gray Gerygone for Norfolk Island's gerygone. In steps 4 to 6 these count as our bird when either:

- It's the bird the recording is of.
- The cacophony model finds our bird in the same window, and the recording is from Australia, New Zealand or nearby islands. Elsewhere, BirdNET's species may be the right one.

7. **Build the dataset.**
    - Up to 4 main samples are taken from each track, and one from each background bird track.
    - Song thrush (`sonthr1`) main tags are only used where both models agree, because BirdNET alone tagged it too often. Other birds can come from either model.
    - Samples are removed if BirdNET hears no bird and there is no clear signal.

8. **Use it all for training.** The build makes no test set, and its validation records are moved into training.

## Example

A yellowhammer recording has a track at 10–16s.

- Both models find yellowhammer at 10–13s, and nowhere else.
- BirdNET also hears a blackbird at 10–13s with a score of 0.6, and at 13–16s with 0.7.
- The cacophony model finds the blackbird at 13–16s only.

The result is three tracks:

| Track | Main tag | Secondary tag |
|---|---|---|
| 10–13s (shortened original) | yellowhammer | |
| 10–13s (new) | yellowhammer | blackbird (soft) |
| 13–16s (new) | blackbird | |

If only BirdNET had found the blackbird at 13–16s, that track would have only a soft label and wouldn't be used.

Where tracks overlap like the first two, near-identical samples are only kept once.

## Running it

`xeno_data.sh` runs every step:

```bash
# everything, including downloading
./xeno_data.sh

# without downloading more recordings
./xeno_data.sh --skip-download

# only retag and rebuild, from the predictions already saved
./xeno_data.sh --skip-download --skip-predictions
```

- Downloading needs a xeno-canto API key, in `XENO_CANTO_KEY` or `xenokey.txt`. Recordings already downloaded are skipped.
- The birds to download are listed in `scripts/xeno_rare_labels.py`, up to 300 recordings for each. Add `--dry-run` to that script to see what it would download.
- `BASE` is the model that tags the recordings, for example `BASE=spectv15All ./xeno_data.sh`.
- It doesn't train a model. To train with the result, include `/data2/audio-training/audio-training/xenocanto/training-data` in `train.sh`'s `--extra-dirs`.
- The last run's tags and shortened tracks are undone before the models are run, so they see the original tracks.

| Steps | Script |
|---|---|
| 1 | `scripts/xeno_rare_labels.py`, which uses `xenodownloader.py` |
| 2 and 3 | `addtracks.py` |
| 4 to 6 | `scripts/auto_tagger.py` with `--both-tags --window-tracks --shrink-tracks` |
| 7 and 8 | `build.py`, then `xeno_data.sh` moves the validation records |
