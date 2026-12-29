# Audio Model

## Training a new model

Build the datasets in this order, then train. Run everything on the training machine with nothing else using the GPUs. Each script lists its options at the top.

`MODEL` is the latest trained model, in `train/checkpoints`. It is used to find where the birds are in the recordings.

```bash
MODEL=spectv14Cap5000Xenov4Autov3
```

### Optional: back up the metadata

Steps 1 and 2 edit the metadata `.txt` files of the tier1 and cacophony recordings. This copies just those files, not the audio, into a folder with today's date:

```bash
BACKUP=/data2/audio-training/metadata-backup/$(date +%F)
mkdir -p $BACKUP
rsync -am --include='*/' --include='*.txt' --exclude='*' /data2/audio-training/tier1 /data/audio-data/audio-rec $BACKUP/
```

To put them back, set `BACKUP` to the folder to restore from:

```bash
rsync -a $BACKUP/tier1/ /data2/audio-training/tier1/
rsync -a $BACKUP/audio-rec/ /data/audio-data/audio-rec/
```

### 1. Tier1 data

```bash
BASE=$MODEL ./tier1_data.sh
```

See [Tier1Tagging.md](Tier1Tagging.md).

### 2. Cacophony data

```bash
# remove the last run's automatic tags, so they aren't treated as people's
python3 scripts/auto_tagger.py /data/audio-data/audio-rec --agreed-windows --restore-only

# signals, loudness and BirdNET results on every track, ones already done are skipped
python3 addtracks.py /data/audio-data/audio-rec --birdnet-overlap 2 --redo-birdnet --no-geo --no-perch --no-cacophony

# score the tracks people tagged
./embed_analyse.sh train/checkpoints/$MODEL/$MODEL.keras

# main, noise and auto noise datasets
./confirmed_build.sh train/checkpoints/$MODEL/$MODEL.keras

# auto tags dataset, uses the main dataset's split so has to be after it
./cacophony_auto_build.sh
```

- `SKIP_REBUILD_AUTO_NOISE=1 ./confirmed_build.sh ...` keeps the last auto noise dataset, to save time when no recordings have been added.
- `cacophony_auto_build.sh` always uses `spectv14Cap5000Xenov4`, which is written into it.
- **New recordings** also need Perch results before `confirmed_build.sh`. The first command skips recordings already done, the second always analyses all of them:

    ```bash
    python3 perchembed.py /data/audio-data/audio-rec --full-track \
        --out /data2/audio-training/perchembeddings-cacophony
    python3 perchembed.py --analyse --out /data2/audio-training/perchembeddings-cacophony \
        --flags-out /data2/audio-training/perchembeddings-cacophony/perch-flags.csv
    ```

See [CacophonyTagging.md](CacophonyTagging.md).

### 3. Other datasets

ESC-50, UrbanSound8K and the animal sounds.

```bash
./other_data.sh
```

See [OtherDatasetsTagging.md](OtherDatasetsTagging.md).

### 4. Xeno-canto data

This needs an API key, in `XENO_CANTO_KEY` or `xenokey.txt`.

```bash
BASE=$MODEL ./xeno_data.sh
```

See [XenoCantoTagging.md](XenoCantoTagging.md).

### 5. Train

```bash
python3 audiomodel.py \
    --run-name <new model name> \
    --epochs 25 --patience 8 \
    --label-cap 5000 \
    -d /data2/audio-training/audio-training/training-data/ \
    --second-dataset-dir /data2/audio-training/audio-training/tier1-hinted/training-data/ \
    --noise-dirs \
        /data2/audio-training/audio-training/training-data/noise \
        /data2/audio-training/audio-training/training-data/auto-noise \
        /data2/audio-training/audio-training/other-datasets/training-data/noise \
        /data/audio-data/other-datasets/noise-dataset/ambient-noise/ \
    --extra-dirs \
        /data2/audio-training/audio-training/cacophony-auto/training-data \
        /data2/audio-training/audio-training/xenocanto/training-data \
        /data2/audio-training/audio-training/other-datasets/training-data \
        /data2/audio-training/audio-training/animal-sounds/training-data
```

| Dataset | Folder | Made by |
|---|---|---|
| Cacophony, tagged by people | `training-data` | `confirmed_build.sh` |
| Cacophony noise | `training-data/noise` | `confirmed_build.sh` |
| Cacophony auto noise | `training-data/auto-noise` | `confirmed_build.sh` |
| Cacophony auto tags | `cacophony-auto/training-data` | `cacophony_auto_build.sh` |
| Tier1 | `tier1-hinted/training-data` | `tier1_data.sh` |
| Xeno-canto | `xenocanto/training-data` | `xeno_data.sh` |
| ESC-50 and UrbanSound8K | `other-datasets/training-data`, noise in its `noise` folder | `other_data.sh` |
| Animal sounds | `animal-sounds/training-data` | `other_data.sh` |
| Ambient noise | `/data/audio-data/other-datasets/noise-dataset/ambient-noise` | Made earlier, no script |

Folders are in `/data2/audio-training/audio-training/` unless given in full.

`train.sh` is a shortcut whose default folders are the older tier1, ESC-50 and animal datasets, so use the command above.

## Ebird Grid data

`python3 ebirdgrid.py <path to ebird csv data>`
This will generate a json file (species_per_square.json) containing metadata on species observed in each roughtly 10 by 10 km Square in New Zealand.

For each square the metadata will give a count of species per month of the year.

This file is used by audio model predictions to filter out predictions on species that haven't been observed in a grid
```
{
    "latest_obs_date": "2025-03-31T00:00:00",
    "generated": "2025-08-20T11:14:46.052601",
    "source": "ebirdmeta.csv",
    "grid_meta": [
        {
            "region_code": null,
            "bounds": [
                -180.0676871825725,
                -44.819371497461844,
                -179.91212181742748,
                -44.71911590253815
            ],
            "species_per_month": {
                "brbpri1": {
                    "1": 0,
                    "2": 0,
                    "3": 0,
                    "4": 0,
                    "5": 0,
                    "6": 0,
                    "7": 0,
                    "8": 0,
                    "9": 0,
                    "10": 0,
                    "11": 0,
                    "12": 0,
                },
            }
        }
    ]
}
```
