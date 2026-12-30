from enum import IntEnum
# when training the keys here will be relabeld to the values, can be used to merge multiple species into a single label
# i.e red and yellow parekeets into parakeet
RELABEL_MAP = {
    "gragoo1": "cangoo",
    "x00458": "duck",
    "mallar3": "duck",
    "parshe1": "duck",
    # chickens are trained as rooster (one step only, so straight there)
    "domestic-chicken": "rooster",
    "chicken": "rooster",
    "hen": "rooster",
    "redjun": "rooster",
    "redjun1": "rooster",
    "yeepen1": "litpen1",
    "yefpar3": "parake",
    "refpar4": "parake",
    "noipar1": "parake",
    "nezrob2": "nezrob3",
    "redpol1": "comred",
    "blbgul1": "gull",
    "silgul2": "gull",
    "kelgul": "gull",
    "larus": "gull",
    "rebgul1": "gull",
    # oystercatchers sound alike and people often only tag "oystercatcher"
    # (oyster1). BirdNET's Eurasian one is an alias in scripts/auto_tagger.py
    "varoys1": "oyster1",
    "soioys1": "oyster1",
    "chaoys1": "oyster1",
    "new zealand dotterel": "rebdot1",
    "dobplo1": "rebdot1",
    "sackin1": "sackin3",
    "brncre": "pipipi1",
    "criros2": "rosella",
    "easros1": "rosella",
    # little owl isn't merged into morepork, it sounds different (a higher
    # single "kiew") and isn't trained, its samples are negatives
    "grskiw1": "kiwi",
    "sobkiw2": "kiwi",
    "sobkiw1": "kiwi",
    "okbkiw1": "kiwi",
    "kiwi1": "kiwi",
    "nibkiw1": "kiwi",
    "liskiw1": "kiwi",
    "sobkiw3": "kiwi",
    "sbweye1": "silver3",
    "mohoua novaeseelandiae": "pipipi1",
    "baicra1": "baicra4",
    "norfolk morepork": "morepo2",
    "norfolk golden whistler": "y01193",
    "gobwhi1": "y01193",
    # Norfolk's fantail is a Gray Fantail, people tag it "fantail" which is
    # nezfan1, and BirdNET and the geo model call it gryfan1
    "gryfan1": "nezfan1",
    # subspecies of trained species
    "tomtit2": "tomtit1",
    "tomtit3": "tomtit1",
    "nezpig1": "nezpig2",
    "rebdot2": "rebdot1",
    "rebdot3": "rebdot1",
    # Pacific white tern, the one in NZ and Norfolk. A subspecies of whiter in
    # the 2024 taxonomy, eBird has since split it as Gygis candida
    "whiter4": "whiter",
    # south island kokako (presumed extinct, unconfirmed reports on the West
    # Coast and in Southland) would sound like the north island one, so its
    # ebird id goes in the label's ebird ids for location filtering
    "kokako4": "kokako3",
    # untrained species that sound like a trained one, so they aren't negatives
    "aussho1": "duck",
    "gretea1": "duck",
    "bluduc1": "duck",
    "nezpig3": "nezpig2",
    "chiger2": "gryger1",
    "charob1": "nezrob3",
    "blfter1": "sooter1",
    "whfter1": "sooter1",
}


# add labels you want regardless of number of samples
# birds from ALL_BIRDS are also added if they have over 50 train samples, over
# 50 train recordings and at least MIN_VAL_RECS (10) validation recordings, see
# tfdataset.set_specific_by_count
BIRD_TRAIN_LABELS = [
    "ausbit1",
    "ausmag2",
    "eurbla",
    "gryger1",
    "houspa",
    "kiwi",
    "morepo2",
    "nezfan1",
    "redjun",
    "silver3",
    "sonthr1",
    "tui1",
    "y01193",
    "kokako3",
    # all dotterels are merged into this (RELABEL_MAP)
    "rebdot1",
    # all gulls (larus, rebgul1, blbgul1, kelgul, silgul2) are merged into this,
    # about 39 train recordings so under the 50 set_specific_by_count needs.
    # Without it gull calls were called morepork
    "gull",
    # kereru, about 24 train recordings and 8 validation recordings so under
    # what set_specific_by_count needs, more from scripts/xeno_rare_labels.py
    "nezpig2",
]
from utils import get_all_birds

ALL_BIRDS = get_all_birds()
ALL_BIRDS.append("bird")
ALL_BIRDS.append("gull")
ALL_BIRDS.append("dove")
ALL_BIRDS.append("kiwi")
ALL_BIRDS.append("norfolk silkeye")
ALL_BIRDS.append("tree-weta")
ALL_BIRDS.append("new zealand dotterel")
ALL_BIRDS.append("rooster")


# NOISE SECTION
NOISE_LABELS = [
    "Acoustic_guitar",
    "Bass_guitar",
    "Clapping",
    "Coin_(dropping)",
    "Crash_cymbal",
    "Dishes_and_pots_and_pans",
    "Engine",
    "Fart",
    "Fire",
    "Fireworks",
    "Glass",
    "Hi-hat",
    "Piano",
    "Rain",
    "Slam",
    "Squeak",
    "Tearing",
    "Walk_or_footsteps",
    "Wind",
    "Writing",
    "air_conditioner",
    "airplane",
    "beach",
    "breathing",
    "brown",
    "brushing_teeth",
    "campfire",
    "can_opening",
    "car_horn",
    "chainsaw",
    "chirping_birds",
    "church_bells",
    "city",
    "clapping",
    "clock_alarm",
    "clock_tick",
    "construction",
    "crackling_fire",
    "door_wood_creaks",
    "door_wood_knock",
    "drilling",
    "drinking_sipping",
    "engine",
    "engine_idling",
    "factory",
    "fan",
    "fireworks",
    "footsteps",
    "forest",
    "glass_breaking",
    "gun_shot",
    "hand_saw",
    "helicopter",
    "jackhammer",
    "keyboard_typing",
    "library",
    "mouse_click",
    "noise",
    "planecabin",
    "pouring_water",
    "rain",
    "rainforest",
    "river",
    "sea_waves",
    "siren",
    "snoring",
    "starship",
    "static",
    "thunderstorm",
    "toilet_flush",
    "train",
    "vacuum_cleaner",
    "vehicle",
    "washing_machine",
    "water",
    "water_drops",
    "white",
    "wind",
]

ANIMAL_LABELS = [
    # "bear",
    "cat",
    "cow",
    "dog",
    "dog_bark",
    # "dolphin",
    # "donkey",
    # "elephant",
    # "frog",
    "horse",
    # "monkey",
    "pig",
    "possum",
    "brushtail possum",
    "deer",
    "goat",
    "rodent",
    "sheep",
]

INSECT_LABELS = ["crickets", "insects"]

HUMAN_LABELS = [
    "Breathing",
    "Coughing",
    "Crying baby",
    "Laughing",
    "Sneezing",
    "children_playing",
    "coughing",
    "crying_baby",
    "laughing",
    "sneezing",
]


# generic tags (not species codes) whose birds are all untrained here, kept as
# negatives like untrained species (tfdataset.is_untrained_species)
UNTRAINED_GROUPS = [
    "dove",  # spotted dove, rock pigeon, barbary dove, kereru
    "oyster1",  # oystercatcher sp.
]

EXTRA_LABELS = ["rooster", "frog", "insect", "human", "noise", "animal"]
OTHER_LABELS = []
# never trained on, even if they have enough samples. Samples with only these
# labels are dropped, samples with other labels too keep the other labels
EXCLUDED_LABELS = [
    "frog",
    "weta",
    "tree-weta",
    # not used by scripts/soundata_download.py, bird clips from overseas and
    # music that often has singing. chirping_birds is also in NOISE_LABELS, this
    # stops it being trained as noise
    "chirping_birds",
    "crow",
    "street_music",
]


for l in NOISE_LABELS:
    if l != "noise":
        RELABEL_MAP[l] = "noise"


for l in HUMAN_LABELS:
    if l != "human":
        RELABEL_MAP[l] = "human"


for l in OTHER_LABELS:
    if l != "other":
        RELABEL_MAP[l] = "other"


for l in ANIMAL_LABELS:
    if l != "animal":
        RELABEL_MAP[l] = "animal"


class TagFrom(IntEnum):
    """Who put a label on a sample, saved per label in the tfrecords
    (audio/tag_from, in audio/class/ebird's order) so training can leave some
    out (audiomodel.py --label-sources). Lower is more trusted, a label given
    by several tracks keeps the lowest"""

    HUMAN = 0
    # scripts/auto_tagger.py tags by their "from": both models agreed, or one
    BOTH = 1
    BIRDNET = 2
    CACOPHONY = 3
    # neither model found it, the probe did (auto_tagger.py PROBE_FALLBACK)
    PROBE = 4


# auto_tagger.py's "from" values, a tag without one is a person's
TAG_FROM = {
    "both": TagFrom.BOTH,
    "birdnet": TagFrom.BIRDNET,
    "cacophony": TagFrom.CACOPHONY,
    "probe": TagFrom.PROBE,
}
