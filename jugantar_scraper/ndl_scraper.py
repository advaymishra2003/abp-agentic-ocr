#!/usr/bin/env python3
"""
Download old newspaper page images from NDLI (https://www.ndl.gov.in/ndl_nw)
and save them as   <out>/<paper>/<YYYY>/<YYYY-MM-DD>/page_001.jpg

How it works
------------
Each page has a public viewer at
    /module-viewer/viewer.php?id=<collection>/<handle>/<item_id>&domain=nw
whose HTML contains the full-resolution image link  /serveFile/<collection>/<token>.
Missing items return HTTP 500.

Two modes:

  1. date  - for papers whose item IDs encode the date and page
             (Jugantar: 1947_08_15_P001, 1938_02_19_special_P001).
             The script walks every date in --start..--end, pages P001, P002, ...
             until a page is missing.

  2. manifest - for papers with opaque IDs (Amrita Bazar, Mukti, ...).
             Supply a CSV with columns  paper,date,page,item_path
             e.g.  amrita_bazar,1948-01-30,1,csssc_abp/abp/37523

Files that already exist are skipped, so you can stop and re-run safely.
"""

import argparse
import csv
import datetime as dt
import logging
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://www.ndl.gov.in"
VIEWER = BASE + "/module-viewer/viewer.php"
SERVEFILE_RE = re.compile(r'url:\s*"(/serveFile/[^"]+)"')

# Papers whose item IDs follow  YYYY_MM_DD[_suffix]_P###
DATE_PAPERS = {
    "jugantar": {
        "prefix": "csssc_jugantar/jugantar",
        "suffixes": ["", "_special"],  # regular issue + special editions
    },
}

log = logging.getLogger("ndl")


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = (
        "Mozilla/5.0 (research scraper; newspaper archive download) python-requests"
    )
    retry = Retry(
        total=5,
        backoff_factor=2,
        status_forcelist=[429, 502, 503, 504],  # 500 means "no such page", don't retry
        allowed_methods=["GET"],
    )
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=8))
    return s


class Scraper:
    def __init__(self, out: Path, delay: float):
        self.out = out
        self.delay = delay
        self.session = make_session()

    def _sleep(self):
        time.sleep(self.delay * random.uniform(0.7, 1.3))

    def image_url(self, item_path: str) -> str | None:
        """Return the serveFile URL for an item, or None if the item doesn't exist."""
        self._sleep()
        r = self.session.get(VIEWER, params={"id": item_path, "domain": "nw"}, timeout=60)
        if r.status_code == 500:
            return None
        r.raise_for_status()
        m = SERVEFILE_RE.search(r.text)
        return BASE + m.group(1) if m else None

    def download(self, url: str, dest: Path):
        self._sleep()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with self.session.get(url, timeout=120, stream=True) as r:
            r.raise_for_status()
            ctype = r.headers.get("Content-Type", "")
            if not ctype.startswith("image/"):
                raise RuntimeError(f"unexpected content type {ctype!r} for {url}")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 16):
                    f.write(chunk)
        tmp.rename(dest)

    def fetch_page(self, item_path: str, dest: Path) -> bool:
        """Download one page. Returns False if the page doesn't exist."""
        if dest.exists():
            return True
        url = self.image_url(item_path)
        if url is None:
            return False
        self.download(url, dest)
        log.info("saved %s", dest.relative_to(self.out))
        return True

    # ---- date mode -------------------------------------------------------
    def scrape_issue(self, paper: str, day: dt.date, suffix: str, max_pages: int) -> int:
        cfg = DATE_PAPERS[paper]
        folder_name = day.isoformat() + suffix
        folder = self.out / paper / f"{day.year}" / folder_name
        saved = 0
        for page in range(1, max_pages + 1):
            item = f"{cfg['prefix']}/{day:%Y_%m_%d}{suffix}_P{page:03d}"
            dest = folder / f"page_{page:03d}.jpg"
            try:
                if not self.fetch_page(item, dest):
                    break
                saved += 1
            except Exception as e:  # keep going on one bad page
                log.error("failed %s: %s", item, e)
        if saved == 0:
            log.debug("no issue: %s %s%s", paper, day, suffix)
        return saved

    def scrape_dates(self, paper, start, end, workers, max_pages):
        days = [start + dt.timedelta(n) for n in range((end - start).days + 1)]
        jobs = [(d, sfx) for d in days for sfx in DATE_PAPERS[paper]["suffixes"]]
        total = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n in pool.map(lambda j: self.scrape_issue(paper, j[0], j[1], max_pages), jobs):
                total += n
        log.info("done: %d pages present/saved for %s %s..%s", total, paper, start, end)

    # ---- manifest mode ---------------------------------------------------
    def scrape_manifest(self, csv_path: Path, start, end, workers):
        rows = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                day = dt.date.fromisoformat(row["date"])
                if start <= day <= end:
                    rows.append(row)

        def job(row):
            day = dt.date.fromisoformat(row["date"])
            dest = (self.out / row["paper"] / f"{day.year}" / row["date"]
                    / f"page_{int(row['page']):03d}.jpg")
            try:
                if not self.fetch_page(row["item_path"], dest):
                    log.warning("not found: %s", row["item_path"])
            except Exception as e:
                log.error("failed %s: %s", row["item_path"], e)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(job, rows))
        log.info("done: %d manifest rows processed", len(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--paper", choices=sorted(DATE_PAPERS), default="jugantar",
                   help="date-mode paper (default: jugantar)")
    p.add_argument("--manifest", type=Path, help="CSV of paper,date,page,item_path (manifest mode)")
    p.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(1937, 1, 1),
                   help="first date, YYYY-MM-DD (default 1937-01-01)")
    p.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(1980, 12, 31),
                   help="last date, YYYY-MM-DD (default 1980-12-31)")
    p.add_argument("--out", type=Path, default=Path("newspapers"), help="output folder")
    p.add_argument("--workers", type=int, default=2, help="parallel downloads (be gentle; default 2)")
    p.add_argument("--delay", type=float, default=1.0, help="seconds between requests per worker")
    p.add_argument("--max-pages", type=int, default=60, help="safety cap on pages per issue")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    if a.start > a.end:
        sys.exit("--start must be on or before --end")

    s = Scraper(a.out, a.delay)
    if a.manifest:
        s.scrape_manifest(a.manifest, a.start, a.end, a.workers)
    else:
        s.scrape_dates(a.paper, a.start, a.end, a.workers, a.max_pages)


if __name__ == "__main__":
    main()
