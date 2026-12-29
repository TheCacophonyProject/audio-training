# How the other datasets are created

Three public or downloaded sound collections add background noise and animal sounds to training. Nobody at Cacophony tagged these: each clip comes with one label for the whole clip.

| Source | Gives | Training folder | Used as |
|---|---|---|---|
| Ambient noise | Noise | `noise-dataset/ambient-noise` | Background noise |
| ESC-50 | Noise | `noise-dataset/esc-50-noise` | Background noise |
| ESC-50 | Animals | `animal-dataset/esc-50-animal` | `animal` examples |
| Animal sounds | Animals | `animal-dataset/animal-sounds` | `animal` examples |

The folders are in `/data/audio-data/other-datasets/`. Noise folders are passed to training with `--noise-dirs`, and animal folders with `--extra-dirs`.

### Sources

- **ESC-50:** <https://github.com/karolpiczak/esc-50>. 2,000 clips of 5s, 40 for each of 50 sounds. Its licence is Creative Commons Attribution Non-Commercial.
- **Animal sounds:** <https://www.kaggle.com/datasets/rushibalajiputthewad/sound-classification-of-animal-voice>. Kaggle lists its licence as unknown.
- **Ambient noise:** <https://urbansounddataset.weebly.com/urbansound8k.html> (UrbanSound8K), **to be confirmed**. The code that made this dataset doesn't fit UrbanSound8K:
    - It reads a CSV with the columns id, file, label and duration, which isn't the layout of UrbanSound8K's CSV.
    - When it was made, 8 of UrbanSound8K's 10 classes, such as `air_conditioner` and `jackhammer`, weren't in our labels so would have been dropped. Only `car_horn` and `siren` were. They have since been added.
    - UrbanSound8K clips are 4s or shorter, but this dataset was treated as longer recordings.

## How they were made

They were made with `otherdata.py --csv <file>`, without finding tracks or running any models.

1. **Read the label of each clip from the collection's CSV.** For animal sounds, the label is the name of the folder the clip is in.

2. **Keep only noise and animal clips.**
    - Noise includes sounds such as rain, wind, engines and footsteps.
    - Animals are cat, cow, deer, dog, goat, horse, pig, possum, rodent and sheep, where the collection has them. They are all trained as one label, `animal`.
    - Everything else is dropped. For ESC-50 that is rooster, hen, crow, frog, insects, crickets and human sounds.

3. **Choose the audio.**
    - ESC-50 and animal sounds: one random 3s section of each clip.
    - Ambient noise: several 3s samples from across each clip, as these recordings are longer.

4. **Split into train, validation and test.**
    - ESC-50 and animal sounds are split randomly by clip.
    - Ambient noise is all used for training.

5. **Write the noise and animal datasets separately**, to `training-data/noise` and `training-data/animal` beside the CSV. These were then put in the folders above.

### Known problems

- **Some animal samples may miss the animal.** The 3s section is random, and short ESC-50 sounds are padded with silence to 5s.
- **Some noise contains birds.** ESC-50's `chirping_birds`, and `forest` and `rainforest` where a collection has them, count as noise. The auto noise dataset treats these labels as too likely to have birds in them.
- **The split can share recordings.** 795 of ESC-50's 2,000 clips share their original recording with another clip, and those can end up in different sets.

## Downloading and labelling them with a script

`scripts/soundata_download.py` downloads ESC-50 and UrbanSound8K with [soundata](https://github.com/soundata/soundata), and labels the clips so `addtracks.py` and `build.py` can make the datasets. BirdNET is the only model needed.

`other_data.sh` runs steps 1 to 3 below, and builds the [animal sounds](#animal-sounds). `--skip-download` leaves out the download, and `--skip-predictions` with it only redoes the builds, from the saved tracks, labels and BirdNET results.

```bash
./other_data.sh
```

1. **Download and label the clips.** This gets both datasets, each in its own folder (`esc50` and `urbansound8k`).

    ```bash
    pip install soundata "librosa>=0.10,<1.0"
    python3 scripts/soundata_download.py /data/audio-data/other-datasets/soundata
    ```

    - To download only one, add its name to the command: `--datasets esc50`, or `--datasets urbansound8k`.
    - Every file is checked against soundata's checksums. ESC-50 is a 0.6GB download. UrbanSound8K is 6GB, and needs about 14GB free while it unpacks.
    - Each clip gets one track with its label, from the first to the last sound, leaving out the silent padding.
    - The original Freesound recording is saved as the `stationId`, so `build.py` keeps clips of one recording in the same set.

2. **Find the signals and loudness, and run BirdNET:**

    ```bash
    python3 addtracks.py /data/audio-data/other-datasets/soundata --no-perch --no-cacophony
    ```

    BirdNET is used to find noise clips with a bird in the background. The cacophony model isn't, as it may have been trained with these clips as noise.

3. **Build one dataset from both.** Both come from Freesound, so building them together keeps clips of the same recording in the same set.

    ```bash
    python3 build.py -d /data/audio-data/other-datasets/soundata --no-filter --noise-birdnet-conf 0.3 <output dir>
    ```

    - Noise samples go to `training-data/noise`, and the rest to `training-data`.
    - Noise samples where BirdNET hears a bird, with a confidence of at least 0.3, are dropped. Every build does this check, at 0.5 by default. Listen to a few of the dropped clips, as BirdNET can mistake other sounds for birds.
    - Animal, rooster, insect and human samples aren't checked. `--no-filter` turns off the checks for our own bird recordings.

4. **Train with it.** Add `<output dir>/training-data/noise` to `--noise-dirs` and `<output dir>/training-data` to `--extra-dirs`. Take out the old `esc-50-noise` and `esc-50-animal` folders, or the same clips are used twice and can be in training in one and validation or test in the other.

### Labels

| Collection | Its label | Ours |
|---|---|---|
| ESC-50 | Noise, animal and human sounds | Kept as they are |
| ESC-50 | `hen`, `rooster` | `rooster` |
| ESC-50 | `insects`, `crickets` | `insect` |
| ESC-50 | `chirping_birds`, `crow`, `frog` | Not used |
| UrbanSound8K | `air_conditioner`, `car_horn`, `drilling`, `engine_idling`, `gun_shot`, `jackhammer`, `siren` | Kept as they are (noise) |
| UrbanSound8K | `dog_bark` | Kept as it is (animal) |
| UrbanSound8K | `children_playing` | Kept as it is (human) |
| UrbanSound8K | `street_music` | Not used |

Labels kept as they are come from the noise, animal and human lists in `birdsconfig.py`, and are trained as `noise`, `animal` and `human`. The others are set in `LABELS` at the top of the script.

### What is different from the current datasets

- Samples are placed on the sound, not at random.
- Clips from the same recording stay in one set.
- `chirping_birds` is no longer used as noise. Other noise clips are checked with BirdNET.
- Rooster, insect and human clips are kept.
- There are validation and test sets for noise too.

The ambient noise collection isn't in soundata, so this doesn't replace it.

## Animal sounds

The animal sounds aren't in soundata. The clips are already in `/data/audio-data/animal-sounds/Animal-Soundprepros/<label>/*.wav`, and `other_data.sh` builds them as a dataset of their own:

1. **Make the metadata.** `addtracks.py`, without any models, writes a `.txt` for each clip, with tracks where it finds a sound. The tracks have no labels yet.

    ```bash
    python3 addtracks.py /data/audio-data/animal-sounds/Animal-Soundprepros --no-birdnet --no-perch --no-cacophony
    ```

2. **Label the tracks with their folder's name.**

    ```bash
    python3 scripts/label_folders.py /data/audio-data/animal-sounds/Animal-Soundprepros
    ```

    - Folders with a noise, animal or human label in `birdsconfig.py` are used, such as `Dog` or `Sheep`. Upper or lower case doesn't matter.
    - `Chicken`, `Hen` and `Rooster` are labelled `rooster`.
    - Clips in any other folder, such as `Lion` or `Frog`, get no label, so the build drops them. The script lists these folders.
    - A clip where no track was found, such as a steady sound, gets one track from its first to its last sound. Silent clips aren't used.
    - The folder's name is added to each clip's id, as clips in different folders can have the same file name.

3. **Run step 1 again.** This adds the loudness of the tracks made in step 2. Clips that are done are skipped.

4. **Build the dataset:**

    ```bash
    python3 build.py -d /data/audio-data/animal-sounds/Animal-Soundprepros --no-filter <output dir>
    ```

5. **Train with it.** Add `<output dir>/training-data` to `--extra-dirs`, in place of the old `animal-sounds` folder.

BirdNET isn't run, as only noise samples are checked for birds. The clips are split by file, because nothing says which came from the same recording. If the collection cut several clips from one recording, they can end up in different sets.
