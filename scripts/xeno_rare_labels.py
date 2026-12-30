"""Download Xeno-canto recordings for every label that needs more training data
(nextsteps.md section 2), with xenodownloader.py: New Zealand recordings
first, then the rest of the world, no imitation or playback.

Each label gets its own folder under --out. A label made of several species
(duck, gull, rosella, sooter1) splits its --limit between them, by scientific
name so names like "redpoll" can't match the wrong species.

    XENO_CANTO_KEY=... python3 scripts/xeno_rare_labels.py /data/audio-data/xeno
    python3 scripts/xeno_rare_labels.py /data/audio-data/xeno --labels yellow2 comred --dry-run
"""

import argparse
import logging
import math
import subprocess
import sys
from pathlib import Path

DOWNLOADER = Path(__file__).resolve().parent.parent / "xenodownloader.py"

# label: [(genus, species), ...], label codes as in birdsconfig.py
LABELS = {
    # common on Summit Road and weak there
    "yellow2": [("emberiza", "citrinella")],
    # NZ redpolls are lesser redpolls, keep common redpoll too (redpol1)
    "comred": [("acanthis", "cabaret"), ("acanthis", "flammea")],
    "dunnoc1": [("prunella", "modularis")],
    "sonthr1": [("turdus", "philomelos")],
    # weak in the test set
    "duck": [
        ("anas", "platyrhynchos"),  # mallard
        ("anas", "superciliosa"),  # grey duck
        ("tadorna", "variegata"),  # paradise shelduck
        ("anas", "gracilis"),  # grey teal
        ("spatula", "rhynchotis"),  # australasian shoveler
        ("hymenolaimus", "malacorhynchos"),  # blue duck
    ],
    "whiteh1": [("mohoua", "albicilla")],
    "nezfal1": [("falco", "novaeseelandiae")],
    "gull": [
        ("larus", "dominicanus"),  # kelp gull
        ("chroicocephalus", "bulleri"),  # black-billed gull
        ("chroicocephalus", "novaehollandiae"),  # silver / red-billed gull
    ],
    "pipipi1": [("mohoua", "novaeseelandiae")],
    "maslap1": [("vanellus", "miles")],
    "rosella": [("platycercus", "elegans"), ("platycercus", "eximius")],
    # other small labels
    "rettro": [("phaethon", "rubricauda")],
    "ausbit1": [("botaurus", "poiciloptilus")],
    "calqua": [("callipepla", "californica")],
    "rebdot1": [("charadrius", "obscurus"), ("charadrius", "bicinctus")],
    "ausmag2": [("gymnorhina", "tibicen")],
    "houspa": [("passer", "domesticus")],
    "sooter1": [
        ("onychoprion", "fuscatus"),  # sooty tern
        ("chlidonias", "albostriatus"),  # black-fronted tern
        ("sterna", "striata"),  # white-fronted tern
    ],
    # under the 5000 --label-cap in spectv14Cap5000Xenov4Autov3Hinted's training
    # samples (the number after each), fewest first
    "shbcuc1": [("chrysococcyx", "lucidus")],  # 656, chalcites lucidus in eBird
    "purswa6": [("porphyrio", "melanotus")],  # 803
    "sackin3": [("todiramphus", "sanctus")],  # 882, also weak
    "pacrob2": [("petroica", "multicolor")],  # 963, norfolk robin
    "blknod": [("anous", "minutus")],  # 1168
    "kokako3": [("callaeas", "wilsoni")],  # 1422
    "rooster": [("gallus", "gallus")],  # 1905
    "kea1": [("nestor", "notabilis")],  # 2028
    "weka1": [("gallirallus", "australis")],  # 2453
    "parake": [  # 2522
        ("cyanoramphus", "novaezelandiae"),  # red-crowned
        ("cyanoramphus", "auriceps"),  # yellow-crowned
        ("cyanoramphus", "cookii"),  # norfolk island
    ],
    "kiwi": [  # 3101
        ("apteryx", "mantelli"),  # north island brown
        ("apteryx", "australis"),  # southern brown
        ("apteryx", "rowi"),  # okarito brown
        ("apteryx", "owenii"),  # little spotted
        ("apteryx", "maxima"),  # great spotted, was haastii
    ],
    "whiter": [("gygis", "alba")],  # 3330
    "nezrob3": [  # 3930
        ("petroica", "australis"),  # south island
        ("petroica", "longipes"),  # north island
    ],
    # over the cap but weak in the same model (F-score under 0.6)
    "tui1": [("prosthemadera", "novaeseelandiae")],  # 0.46
    "eurbla": [("turdus", "merula")],  # 0.60
    # kereru, not a label yet, only 44 samples in tier1 and 6 in our recordings
    "nezpig2": [("hemiphaga", "novaeseelandiae")],
    # not labels yet, common on Summit Road
    "skylar": [("alauda", "arvensis")],
    "eurgol": [("carduelis", "carduelis")],
    "eurgre1": [("chloris", "chloris")],
    "rinphe1": [("phasianus", "colchicus")],
    "litowl1": [("athene", "noctua")],
    # sheep get called parakeet, trained as animal. Only ~15 on Xeno-canto,
    # some are chewing/grazing or have machinery, listen before using
    "sheep": [("ovis", "aries")],
    # also trained as animal
    "goat": [("capra", "hircus")],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 2)[2],
    )
    parser.add_argument("out", type=Path, help="Folder to put a folder per label in")
    parser.add_argument(
        "--limit", type=int, default=300, help="Recordings per label, default %(default)s"
    )
    parser.add_argument(
        "--labels", nargs="+", choices=sorted(LABELS), help="Only these labels"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="List what would be downloaded"
    )
    parser.add_argument("--key", help="Xeno-canto API key, passed to the downloader")
    args, extra = parser.parse_known_args()
    # anything else (--quality, --exclude-type, --no-fill ...) goes to the downloader
    args.extra = extra
    return args


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parse_args()
    failed = []
    for label in args.labels or LABELS:
        species = LABELS[label]
        per_species = math.ceil(args.limit / len(species))
        for genus, sp in species:
            logging.info("%s: %s %s, up to %s", label, genus, sp, per_species)
            cmd = [
                sys.executable,
                str(DOWNLOADER),
                f"gen:{genus} sp:{sp}",
                str(args.out / label),
                "--limit",
                str(per_species),
                *args.extra,
            ]
            if args.key:
                cmd += ["--key", args.key]
            if args.dry_run:
                cmd.append("--dry-run")
            if subprocess.run(cmd).returncode != 0:
                logging.error("%s %s %s failed", label, genus, sp)
                failed.append(f"{label} {genus} {sp}")
    if failed:
        logging.error("Failed: %s", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
