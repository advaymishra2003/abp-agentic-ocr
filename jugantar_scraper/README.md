# Jugantar scraper (NDLI)

`ndl_scraper.py` downloads newspaper page scans from the National Digital Library of India (NDLI),
written for the Bengali daily *Jugantar*.

## How it works

- Every NDLI page has a public viewer page whose HTML contains the link to the full-resolution image.
  The script reads that link and downloads the image. A page that does not exist returns HTTP 500.
- **Date mode (Jugantar):** Jugantar page IDs are built from the date and page number,
  `YYYY_MM_DD_PNNN` (e.g. `1947_08_15_P001` is 15 August 1947, page 1; special editions add
  `_special`). The script walks every date from `--start` to `--end`, requests P001, P002, …
  and stops at the first missing page. A date with no issue fails on page 1 and is skipped.
- **Manifest mode (papers whose IDs carry no date, such as Amrita Bazar Patrika):** give a CSV with
  columns `paper,date,page,item_path`, e.g. `amrita_bazar,1948-01-30,1,csssc_abp/abp/37523`.
  The CSV has to be built separately, because these IDs cannot be generated from dates.
- Files already downloaded are skipped, so a run can be stopped and restarted safely.

Output layout:

```
newspapers/<paper>/<YYYY>/<YYYY-MM-DD>/page_001.jpg      (special editions: <YYYY-MM-DD>_special/)
```

## Running

Needs Python 3.10+ and `requests`:

```bash
pip install requests

# Jugantar, full run (defaults: 1937-01-01 to 1980-12-31, 2 workers, 1 s delay)
python ndl_scraper.py --out newspapers

# A short test first: one month
python ndl_scraper.py --start 1947-08-01 --end 1947-08-31 --out newspapers

# Manifest mode
python ndl_scraper.py --manifest pages.csv --out newspapers
```

Options: `--workers` (parallel downloads, default 2; please keep it low),
`--delay` (seconds between requests per worker, default 1.0), `--max-pages` (cap per issue, default 60),
`-v` (verbose log).

## Result

The full Jugantar run collected every issue NDLI holds for 1937–1980: about 145 GB of page scans
(1714 × 2420 px each), in about 2 days with 2 workers. The scans are not in this repository
because of their size.
