"""Download recordings of a bird from Xeno-canto (API v3), with a cacophony style
metadata .txt next to each file.

New Zealand recordings are downloaded first, as they're closest to our own
recorders, then (unless --no-fill) the rest of the world until --limit is
reached. Within each, better quality recordings come first.

API v3 needs a key, from https://xeno-canto.org/account: give --key, set
XENO_CANTO_KEY or put it in xenokey.txt.

    python3 xenodownloader.py yellowhammer /data/audio-data/xeno/yellow2 --limit 300
    python3 xenodownloader.py 'gen:emberiza sp:citrinella' ./yellow2 --quality B --type song
"""

import argparse
import datetime
import glob
import json
import logging
import os
import re
import time
from pathlib import Path

import requests

API_URL = "https://xeno-canto.org/api/3/recordings"
USER_AGENT = "audio-training-downloader"
QUALITIES = "ABCDE"
DEFAULT_COUNTRY = "New Zealand"
# seconds to wait for a search, and before each retry of one that failed
API_TIMEOUT = 120
RETRY_WAITS = (10, 30, 60, 120)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument(
        "bird",
        help="English name, e.g. yellowhammer, or a raw v3 query with tags, "
        "e.g. 'gen:emberiza sp:citrinella'",
    )
    parser.add_argument("dir", type=Path, help="Directory to download into")
    parser.add_argument(
        "--limit", type=int, help="Most files to download (already downloaded count)"
    )
    parser.add_argument(
        "--country",
        default=DEFAULT_COUNTRY,
        help="Country to download first, default %(default)s. Give '' for "
        "anywhere",
    )
    parser.add_argument(
        "--box",
        help="Instead of --country, a lat/lng box to download first: "
        "LAT_MIN,LNG_MIN,LAT_MAX,LNG_MAX",
    )
    parser.add_argument(
        "--no-fill",
        action="store_true",
        help="Only download from --country/--box, don't fill up to --limit "
        "from the rest of the world",
    )
    parser.add_argument(
        "--quality",
        default="C",
        choices=list(QUALITIES),
        help="Worst Xeno-canto quality to keep, default %(default)s (A, B and "
        "C). Unrated recordings are kept only with E",
    )
    parser.add_argument(
        "--type",
        nargs="+",
        help="Keep only recordings whose type contains one of these, e.g. song "
        "call (call also matches alarm call and flight call)",
    )
    parser.add_argument(
        "--exclude-type",
        nargs="*",
        default=["imitation"],
        help="Skip recordings whose type contains any of these, default "
        "imitation (mimicry of other species). E.g. imitation alarm",
    )
    parser.add_argument(
        "--playback",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep recordings where playback was used, off by default as the "
        "bird is often provoked and the playback itself may be heard",
    )
    parser.add_argument(
        "--max-length", type=float, help="Skip recordings longer than this (seconds)"
    )
    parser.add_argument(
        "--prefer-length",
        type=float,
        default=600,
        help="Download recordings up to this long (seconds) before longer "
        "ones, default %(default)s as addtracks.py skips longer recordings by "
        "default. 0 for no preference",
    )
    parser.add_argument(
        "--key", help="Xeno-canto API key, default $XENO_CANTO_KEY or xenokey.txt"
    )
    parser.add_argument(
        "--per-page", type=int, default=500, help="Results per API page (50-500)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="List what would be downloaded"
    )
    args = parser.parse_args()
    if args.box:
        try:
            args.box = [float(v) for v in args.box.split(",")]
            assert len(args.box) == 4
        except (ValueError, AssertionError):
            parser.error("--box needs LAT_MIN,LNG_MIN,LAT_MAX,LNG_MAX")
    args.key = args.key or os.environ.get("XENO_CANTO_KEY") or read_key()
    if not args.key:
        parser.error(
            "Xeno-canto API v3 needs a key from https://xeno-canto.org/account: "
            "--key, XENO_CANTO_KEY or xenokey.txt"
        )
    return args


def read_key():
    for path in (Path("xenokey.txt"), Path(__file__).parent / "xenokey.txt"):
        if path.exists():
            return path.read_text().strip()
    return None


def bird_query(bird):
    # v3 wants every term tagged, a bare name is taken as the English name
    if ":" in bird:
        return bird
    return f'en:"{bird}"'


def location_query(args):
    if args.box:
        return "box:" + ",".join(f"{v:g}" for v in args.box)
    if args.country:
        return f'cnt:"{args.country}"'
    return ""


def api_get(params):
    """The API's response, tried again if it is slow, drops the connection, is
    busy (429) or has a server error (5xx)"""
    for wait in (*RETRY_WAITS, None):
        try:
            r = requests.get(
                API_URL,
                params=params,
                headers={"User-Agent": USER_AGENT},
                timeout=API_TIMEOUT,
            )
            if r.status_code != 429 and r.status_code < 500:
                return r
            problem = f"status {r.status_code}"
        except (requests.Timeout, requests.ConnectionError) as e:
            # not the message, it can have the url with the key in it
            problem = type(e).__name__
        if wait is None:
            raise SystemExit(
                f"Xeno-canto search failed {len(RETRY_WAITS) + 1} times, last: {problem}"
            )
        logging.warning("Xeno-canto search: %s, trying again in %ss", problem, wait)
        time.sleep(wait)


def search(query, args):
    """Every recording matching query, over all pages"""
    page = 1
    recordings = []
    while True:
        params = {
            "query": query,
            "page": page,
            "per_page": args.per_page,
            "key": args.key,
        }
        # never log the key
        logging.info("Searching %s page %s", query, page)
        r = api_get(params)
        try:
            results = r.json()
        except ValueError:
            r.raise_for_status()
            raise
        if "error" in results:
            raise SystemExit(f"Xeno-canto error for {query}: {results.get('message')}")
        r.raise_for_status()
        recordings.extend(results.get("recordings", []))
        num_pages = int(results.get("numPages", 1))
        if page >= num_pages:
            logging.info(
                "%s: %s recordings", query, results.get("numRecordings", len(recordings))
            )
            return recordings
        page += 1
        time.sleep(1)


def length_seconds(length):
    """Xeno-canto lengths are m:ss or h:mm:ss"""
    if not length:
        return None
    seconds = 0
    try:
        for part in str(length).split(":"):
            seconds = seconds * 60 + float(part)
    except ValueError:
        return None
    return seconds


def in_box(rec, box):
    lat, lng = location(rec)
    if lat is None:
        return False
    return box[0] <= lat <= box[2] and box[1] <= lng <= box[3]


def location(rec):
    lat = rec.get("lat")
    # v2 called it lng, v3 lon
    lng = rec.get("lon", rec.get("lng"))
    try:
        return float(lat), float(lng)
    except (TypeError, ValueError):
        return None, None


def quality_rank(rec):
    q = (rec.get("q") or "").strip().upper()
    # unrated after E
    return QUALITIES.index(q) if q in QUALITIES and q else len(QUALITIES)


def too_long(rec, args):
    """Over --prefer-length, or of unknown length, so downloaded last"""
    if not args.prefer_length:
        return False
    length = length_seconds(rec.get("length"))
    return length is None or length > args.prefer_length


def keep(rec, args):
    if quality_rank(rec) > QUALITIES.index(args.quality):
        return False
    rec_type = (rec.get("type") or "").lower()
    if args.type and not any(t.lower() in rec_type for t in args.type):
        return False
    if any(t.lower() in rec_type for t in args.exclude_type or []):
        return False
    if not args.playback and str(rec.get("playback-used", "")).lower() == "yes":
        return False
    if args.max_length is not None:
        length = length_seconds(rec.get("length"))
        if length is None or length > args.max_length:
            return False
    return True


def recording_datetime(rec):
    date = (rec.get("date") or "").strip()
    rec_time = (rec.get("time") or "").strip()
    # unknown parts are 00 or ?, e.g. 2014-05-00, time ?
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", date)
    if not m:
        return None
    year, month, day = (int(v) for v in m.groups())
    month, day = max(month, 1), max(day, 1)
    hour = minute = 0
    t = re.match(r"(\d{1,2})[:.](\d{2})", rec_time)
    if t and int(t.group(1)) < 24 and int(t.group(2)) < 60:
        hour, minute = int(t.group(1)), int(t.group(2))
    try:
        return datetime.datetime(year, month, day, hour, minute)
    except ValueError:
        return None


def filename_for(rec):
    # prefix the id, recordists' file names aren't unique
    name = rec.get("file-name") or f"XC{rec['id']}.mp3"
    if not name.startswith(f"XC{rec['id']}"):
        name = f"XC{rec['id']}-{name}"
    return name.replace("/", "_")


def xeno_rec_id(xeno_id):
    # recording id, prefixed so it can't clash with cacophony recording ids
    return f"xeno-{xeno_id}"


def metadata(rec):
    lat, lng = location(rec)
    dt = recording_datetime(rec)
    return {
        "id": xeno_rec_id(rec["id"]),
        "recordingDateTime": dt.isoformat() if dt else None,
        "location": {"lat": lat, "lng": lng} if lat is not None else {},
        "duration": length_seconds(rec.get("length")),
        "additionalMetadata": {
            "source": "xeno",
            "url": rec.get("url"),
            "xeno-id": rec.get("id"),
            "species": rec.get("en"),
            "scientific": f"{rec.get('gen', '')} {rec.get('sp', '')}".strip(),
            "country": rec.get("cnt"),
            "locality": rec.get("loc"),
            "quality": rec.get("q"),
            "type": rec.get("type"),
            "playback": rec.get("playback-used"),
            # background species, so they aren't trained as absent
            "also": rec.get("also") or [],
            "recordist": rec.get("rec"),
            "licence": rec.get("lic"),
            "sample_rate": rec.get("smp"),
        },
    }


def download_file(url, local_filename):
    # write to a temp name so an interrupted download isn't taken as done
    tmp = local_filename.with_name(local_filename.name + ".part")
    with requests.get(
        url, stream=True, headers={"User-Agent": USER_AGENT}, timeout=120
    ) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    tmp.rename(local_filename)
    return local_filename


def ordered_recordings(args):
    """Recordings to download, preferred location first, best quality first"""
    bird = bird_query(args.bird)
    loc = location_query(args)
    local = search(f"{bird} {loc}".strip(), args) if loc else []
    if args.box:
        # in case the api's box doesn't include its edges the same way
        local = [r for r in local if in_box(r, args.box)]
    rest = []
    if not loc or not args.no_fill:
        local_ids = {r["id"] for r in local}
        rest = [r for r in search(bird, args) if r["id"] not in local_ids]

    ordered = []
    for group, recs in (("local", local), ("rest", rest)):
        kept = sorted(
            (r for r in recs if keep(r, args)),
            key=lambda r: (too_long(r, args), quality_rank(r)),
        )
        logging.info("%s: keeping %s of %s", group, len(kept), len(recs))
        ordered.extend(kept)
    # every match, kept or not, so files already downloaded count whatever
    # the filters were then
    found = {str(r["id"]) for r in local + rest}
    return ordered, found


def existing_ids(folder):
    """Xeno-canto ids already downloaded to folder, from the metadata .txt
    files (any file naming, e.g. the old v2 downloader's) with audio next to
    them"""
    ids = set()
    for meta_file in folder.glob("*.txt"):
        try:
            with open(meta_file) as f:
                meta = json.load(f)
        except (ValueError, OSError):
            continue
        xeno_id = (meta.get("additionalMetadata") or {}).get("xeno-id")
        if xeno_id is None:
            continue
        audio = [
            p
            for p in folder.glob(f"{glob.escape(meta_file.stem)}.*")
            if p.suffix not in (".txt", ".part")
        ]
        if audio:
            ids.add(str(xeno_id))
    return ids


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    recordings, found = ordered_recordings(args)
    already = existing_ids(args.dir) & found
    # files already in the folder count towards the limit
    have = len(already)
    recordings = [r for r in recordings if str(r["id"]) not in already]
    want = len(recordings) if args.limit is None else max(0, args.limit - have)
    want = min(want, len(recordings))
    total = have + want
    logging.info(
        "Already have %s in %s, getting %s more of the %s kept recordings%s",
        have, args.dir, want, len(recordings),
        "" if args.limit is None else f" (--limit {args.limit})",
    )
    for rec in recordings:
        if args.limit is not None and have >= args.limit:
            logging.info("Reached limit of %s", args.limit)
            break
        filename = args.dir / filename_for(rec)
        meta_file = filename.with_suffix(".txt")
        if args.dry_run:
            print(
                rec["id"], rec.get("cnt"), rec.get("q"), rec.get("length"),
                rec.get("type"), filename.name,
            )
            have += 1
            continue
        if not meta_file.exists():
            with open(meta_file, "w") as f:
                json.dump(metadata(rec), f, indent=4)
        if filename.exists():
            # audio without a matching metadata id, e.g. a hand copied file
            logging.debug("Already have %s", filename)
        else:
            url = rec.get("file")
            if not url:
                logging.warning("No file for XC%s", rec["id"])
                continue
            logging.info(
                "%s/%s XC%s %s %s %s",
                have + 1, total, rec["id"], rec.get("cnt"), rec.get("q"),
                rec.get("length"),
            )
            try:
                download_file(url, filename)
            except requests.RequestException as e:
                logging.warning("Couldn't download XC%s: %s", rec["id"], e)
                continue
            downloaded += 1
            time.sleep(0.5)
        have += 1
    logging.info("Downloaded %s, %s in %s", downloaded, have, args.dir)


if __name__ == "__main__":
    main()
