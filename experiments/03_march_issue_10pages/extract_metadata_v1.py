"""
Agentic OCR - Part 2: metadata extraction for Amrita Bazar Patrika.

  A1 (header locator) : crop the top CROP_FRAC of each page
  A2 (header parser)  : Qwen3-VL (MLX, 4-bit) reads date/day/page/volume/issue/edition
  Post-processing     : clean placeholders, normalise day, decide front page by rule,
                        issue-level date consensus, copy front-page fields to all pages,
                        weekday + page-order checks

ASSUMPTION: one folder = one issue (all scans in the folder share a date),
with files sorted in page order. Use --mixed-issues to turn the consensus off.

Usage (from ~/abp-agentic-ocr with `conda activate abp-ocr`):
    python scripts/extract_metadata.py scans/
    python scripts/extract_metadata.py scans/ --crop-frac 0.15      # if headers get cut off

Outputs:
    crops/auto/<page>_header.png   - what Qwen saw (check these when something looks wrong)
    outputs/metadata.json / .csv   - one row per page
"""
import argparse
import csv
import json
import os
import re
import time
from collections import Counter
from datetime import datetime

from PIL import Image
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

MODEL = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

PROMPT = """This is the top strip of a page from the Amrita Bazar Patrika newspaper. It contains the page header and may also contain the start of article headlines.
Extract the header metadata and reply with ONLY a JSON object with exactly these keys:
{"date": "YYYY-MM-DD" or null, "day": string or null, "page": integer or null, "is_front_page": true or false, "volume": string or null, "issue_no": integer or null, "edition": string or null}
Rules:
- Read the date only from the header/dateline. Ignore numbers inside article headlines (e.g. "1946-47" in a headline is NOT the date).
- "No." after "Vol." is the ISSUE number, NOT the page number.
- Page numbers are often written in words, e.g. "Page Four" -> 4. Only fill "page" if the word "Page" appears in the header.
- is_front_page is true only if the large decorative "Amrita Bazar Patrika" masthead title is present.
- volume is the Roman numeral after "Vol.", e.g. "LXXVIII".
- edition is text like "TOWN EDITION" or "DAK EDITION".
- If a field is not printed in the header, use null. Do not guess."""

KEYS = ["date", "day", "page", "is_front_page", "volume", "issue_no", "edition"]
PLACEHOLDERS = {"", "...", "…", "null", "none", "n/a", "unknown", "-"}


# ---------- A1: header locator ----------
def crop_header(path, crop_frac, out_dir):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    header = img.crop((0, 0, w, int(h * crop_frac)))
    out = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + "_header.png")
    header.save(out)
    return out


# ---------- A2: header parser ----------
def parse_json(text):
    """Pull the first {...} block out of the model output."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def run_qwen(model, processor, config, image_path):
    prompt = apply_chat_template(processor, config, PROMPT, num_images=1)
    out = generate(model, processor, prompt, image=[image_path], max_tokens=200, verbose=False)
    return getattr(out, "text", out)  # newer mlx-vlm returns an object, older returns a str


# ---------- post-processing ----------
def clean(rec):
    rec = {k: rec.get(k) for k in KEYS}
    for k, v in rec.items():
        if isinstance(v, str) and v.strip().lower() in PLACEHOLDERS:
            rec[k] = None
    if isinstance(rec["day"], str):
        rec["day"] = rec["day"].strip().capitalize()            # FRIDAY -> Friday
    for k in ("page", "issue_no"):
        try:
            rec[k] = int(rec[k]) if rec[k] is not None else None
        except (TypeError, ValueError):
            rec[k] = None
    if isinstance(rec["is_front_page"], str):
        rec["is_front_page"] = rec["is_front_page"].strip().lower() == "true"
    rec["front_raw"] = bool(rec["is_front_page"])              # keep Qwen's opinion for reference
    # Rule (not Qwen) decides the front page: only the front page prints "Vol." / "No.",
    # and inside pages print "Page <word>". Qwen confuses the small inside-page title with the masthead.
    has_vol_no = rec["volume"] is not None or rec["issue_no"] is not None
    rec["is_front_page"] = has_vol_no and rec["page"] in (None, 1)
    if rec["is_front_page"]:
        rec["page"] = 1
    return rec


def weekday_check(rec):
    """True/False if date and day agree, None if we can't tell."""
    if not rec["date"] or not rec["day"]:
        return None
    try:
        actual = datetime.strptime(rec["date"], "%Y-%m-%d").strftime("%A")
    except ValueError:
        return False
    return actual.lower() == rec["day"].lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan_dir")
    ap.add_argument("--crop-frac", type=float, default=0.13)
    ap.add_argument("--mixed-issues", action="store_true",
                    help="folder contains several issues: skip date consensus and page-order check")
    args = ap.parse_args()

    crop_dir = os.path.join("crops", "auto")
    os.makedirs(crop_dir, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    scans = sorted(f for f in os.listdir(args.scan_dir) if f.lower().endswith(IMG_EXTS))
    print(f"{len(scans)} scans found. Loading {MODEL} ...")
    model, processor = load(MODEL)
    config = load_config(MODEL)

    rows = []
    for name in scans:
        t0 = time.time()
        header_path = crop_header(os.path.join(args.scan_dir, name), args.crop_frac, crop_dir)
        raw = run_qwen(model, processor, config, header_path)
        parsed = parse_json(raw)
        rec = clean(parsed) if parsed else {k: None for k in KEYS}
        rec["file"] = name
        rec["parse_ok"] = parsed is not None
        rec["weekday_ok"] = weekday_check(rec)
        rec["seconds"] = round(time.time() - t0, 1)
        rec["raw"] = raw.strip()
        rows.append(rec)
        print(f"{name}: date={rec['date']} day={rec['day']} page={rec['page']} "
              f"front={rec['is_front_page']} vol={rec['volume']} no={rec['issue_no']} "
              f"ed={rec['edition']} weekday_ok={rec['weekday_ok']} ({rec['seconds']}s)")

    for r in rows:
        r["date_raw"] = r["date"]                               # what Qwen actually read
        r["page_raw"] = r["page"]
        r["notes"] = []

    if not args.mixed_issues:
        # ---- Issue-level date consensus (one folder = one issue) ----
        dates = [r["date"] for r in rows if r["date"]]
        if dates:
            top, votes = Counter(dates).most_common(1)[0]
            if votes > len(dates) / 2:                          # clear majority only
                for r in rows:
                    if r["date"] is None:
                        r["date"] = top
                        r["notes"].append("date_filled_from_issue")
                    elif r["date"] != top:
                        r["date"] = top
                        r["notes"].append("date_corrected_from_issue")
                    if r["notes"] and r["day"] is None:
                        r["day"] = datetime.strptime(top, "%Y-%m-%d").strftime("%A")
                    r["weekday_ok"] = weekday_check(r)
            else:
                for r in rows:
                    r["notes"].append("no_date_majority")

        # ---- Copy volume / issue_no / edition from the front page to every page ----
        fronts = [r for r in rows if r["is_front_page"]]
        if len(fronts) == 1:
            for r in rows:
                for k in ("volume", "issue_no", "edition"):
                    if r[k] is None and fronts[0][k] is not None:
                        r[k] = fronts[0][k]
        elif len(fronts) == 0:
            for r in rows:
                r["notes"].append("no_front_page_in_issue")
        else:
            for r in fronts:
                r["notes"].append("multiple_front_pages")

        # ---- Page-order check: file position should match page number ----
        for i, r in enumerate(rows, start=1):
            if r["page"] is None:
                r["page"] = i
                r["notes"].append("page_filled_from_order")
            elif r["page"] == 1 and not r["is_front_page"] and i != 1:
                # "page 1" on a page that isn't the front page is impossible -> trust file order
                r["page"] = i
                r["notes"].append("page_corrected_from_order")
            elif r["page"] != i:
                r["notes"].append(f"page_order_mismatch(expected {i})")

    # Flag anything that needs a human look
    for r in rows:
        problems = list(r["notes"])
        if not r["parse_ok"]:
            problems.append("no_json")
        if not r["date"]:
            problems.append("no_date")
        if r["page"] is None:
            problems.append("no_page")
        if r["weekday_ok"] is False:
            problems.append("weekday_mismatch")
        r["flags"] = ";".join(problems)

    with open("outputs/metadata.json", "w") as f:
        json.dump(rows, f, indent=2)
    cols = ["file"] + KEYS + ["date_raw", "page_raw", "front_raw", "weekday_ok", "flags", "seconds", "raw"]
    with open("outputs/metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print("\nFinal metadata:")
    for r in rows:
        print(f"  {r['file']}: date={r['date']} (qwen: {r['date_raw']}) day={r['day']} page={r['page']} "
              f"front={r['is_front_page']} vol={r['volume']} no={r['issue_no']} ed={r['edition']}")

    flagged = [r for r in rows if r["flags"]]
    print(f"\nDone. {len(rows)} pages, {len(flagged)} flagged for review.")
    for r in flagged:
        print(f"  {r['file']}: {r['flags']}")
    print("Saved outputs/metadata.json and outputs/metadata.csv")


if __name__ == "__main__":
    main()
