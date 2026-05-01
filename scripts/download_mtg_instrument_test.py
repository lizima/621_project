"""Download MTG-Jamendo instrument-test audio from Jamendo public CDN.

Reads track IDs from data/cmi/MTG/CMI_MTG_instrument.jsonl (test split only),
fetches each as 96kbps mono mp3 from Jamendo, then runs ffmpeg to take the
first 30 s and resample to 16 kHz mono FLAC.

Output layout matches the MTG audio-low scheme so the eval-side path rebase
is just a directory swap + extension swap:
    jsonl path : data/MTG/audio-low/{XX}/{trackid}.low.mp3
    on disk    : data/cmi/MTG/audio-low/{XX}/{trackid}.flac

Usage:
    python scripts/download_mtg_instrument_test.py --limit 3        # smoke test
    python scripts/download_mtg_instrument_test.py --workers 4      # full run
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
JSONL = ROOT / "data/cmi/MTG/CMI_MTG_instrument.jsonl"
OUT_DIR = ROOT / "data/cmi/MTG/audio-low"
TMP_DIR = ROOT / "data/cmi/MTG/.tmp_mp3"
FAIL_LOG = ROOT / "data/cmi/MTG/missing_tracks.txt"

JAMENDO_URL = "https://mp3l.jamendo.com/?trackid={tid}&format=mp31&from=app-devsite"
USER_AGENT = "Mozilla/5.0 (compatible; mtg-instrument-eval/1.0; research)"

CLIP_SECONDS = 30
TARGET_SR = 16000

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger("mtg-dl")


def collect_test_ids(jsonl: Path) -> list[int]:
    seen: set[int] = set()
    ids: list[int] = []
    with jsonl.open() as f:
        for ln in f:
            d = json.loads(ln)
            if d.get("split") != ["test"]:
                continue
            tid = int(d["audio_path"][0].split("/")[-1].split(".")[0])
            if tid not in seen:
                seen.add(tid)
                ids.append(tid)
    return ids


def output_path(tid: int) -> Path:
    bucket = f"{tid % 100:02d}"
    return OUT_DIR / bucket / f"{tid}.flac"


def fetch_mp3(tid: int, dest: Path, retries: int = 3, timeout: int = 90) -> None:
    url = JAMENDO_URL.format(tid=tid)
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with requests.get(
                url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=timeout
            ) as r:
                r.raise_for_status()
                ctype = r.headers.get("Content-Type", "")
                if "audio" not in ctype:
                    raise RuntimeError(f"unexpected content-type: {ctype!r}")
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as fp:
                    for chunk in r.iter_content(chunk_size=64 * 1024):
                        if chunk:
                            fp.write(chunk)
                tmp.rename(dest)
                return
        except Exception as e:
            last_exc = e
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    assert last_exc is not None
    raise last_exc


def cut_and_resample(src: Path, dst: Path) -> None:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src),
        "-ss", "0", "-t", str(CLIP_SECONDS),
        "-vn",
        "-ar", str(TARGET_SR), "-ac", "1",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)


def process_one(tid: int) -> tuple[int, str]:
    out = output_path(tid)
    if out.exists() and out.stat().st_size > 0:
        return tid, "skip"
    out.parent.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = TMP_DIR / f"{tid}.mp3"
    try:
        fetch_mp3(tid, tmp_mp3)
    except Exception as e:
        return tid, f"fail_dl: {type(e).__name__}: {str(e)[:160]}"
    try:
        cut_and_resample(tmp_mp3, out)
    except subprocess.CalledProcessError as e:
        err = (e.stderr or b"").decode("utf-8", errors="replace")[:200]
        return tid, f"fail_ffmpeg: {err}"
    except Exception as e:
        return tid, f"fail_ffmpeg: {type(e).__name__}: {str(e)[:160]}"
    finally:
        tmp_mp3.unlink(missing_ok=True)
    return tid, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="only fetch the first N track ids (smoke test)")
    ap.add_argument("--workers", type=int, default=4,
                    help="concurrent downloads (default 4)")
    args = ap.parse_args()

    ids = collect_test_ids(JSONL)
    if args.limit:
        ids = ids[: args.limit]
    log.info(f"track ids to process: {len(ids)}  (workers={args.workers})")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fails: list[tuple[int, str]] = []
    counts = {"ok": 0, "skip": 0, "fail": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_one, tid): tid for tid in ids}
        with tqdm(total=len(futures), desc="download+cut", unit="trk") as pbar:
            for fut in as_completed(futures):
                tid, res = fut.result()
                if res == "ok":
                    counts["ok"] += 1
                elif res == "skip":
                    counts["skip"] += 1
                else:
                    counts["fail"] += 1
                    fails.append((tid, res))
                pbar.update(1)
                pbar.set_postfix(counts)

    if fails:
        FAIL_LOG.write_text("\n".join(f"{t}\t{m}" for t, m in fails) + "\n")
        log.warning(f"failed: {len(fails)} (logged to {FAIL_LOG})")
    log.info(f"done. ok={counts['ok']} skip={counts['skip']} fail={counts['fail']}")


if __name__ == "__main__":
    main()
