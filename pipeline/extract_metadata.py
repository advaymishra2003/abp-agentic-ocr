"""
Agentic OCR - Part 2: metadata extraction for Amrita Bazar Patrika (folder version).

Pipeline per page:
  A1  header locator : crop the top strip of the page (height depends on page position)
  A2  header parser  : Qwen3-VL (MLX, 4-bit) reads the header and returns JSON
Then per issue (one folder = one issue):
  consistency layer  : majority date, front page by rule, back page by position,
                       page numbers vs. order, copy front-page fields to all pages
Then across issues:
  issue numbers must rise with the date (gaps allowed)
Finally:
  evaluation against the scraper's filename labels (ABP_YYYY-MM-DD_pageNN.jpg).
  The labels are NEVER used to make decisions - only to score the result.

Usage (from the project root, `conda activate abp-ocr`):
    python pipeline/extract_metadata.py data/raw/1946/04_April
    python pipeline/extract_metadata.py data/raw/1946/04_April --run-name 1946-04_qwen8b \
        --model mlx-community/Qwen3-VL-8B-Instruct-4bit
    python pipeline/extract_metadata.py data/raw/1946/04_April --force     # redo finished issues

Outputs go to results/<run-name>/ :
    issues/<issue>.json      one file per issue (lets an interrupted run resume)
    header_crops/<issue>/    exactly what Qwen saw
    metadata.csv / .json     one row per page, all issues
    evaluation.csv           every page where the result disagrees with the scraper label
    summary.txt              accuracy numbers + flagged pages
    run_config.json          settings used for this run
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

DEFAULT_MODEL = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
LABEL_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_page(\d+)", re.I)

# Crop heights as a fraction of page height, chosen from the 1946 scans:
#  - front page: big masthead (the Sunday edition's is the tallest) + dateline
#  - back page : smaller masthead + date
#  - inside    : one header line in the top ~3%
CROP = {"front": 0.18, "back": 0.15, "inside": 0.08}

PROMPT = """This is the top strip of a page from the Amrita Bazar Patrika newspaper. It contains the page header and may also contain the start of article headlines.
Extract the header metadata and reply with ONLY a JSON object with exactly these keys:
{"date": "YYYY-MM-DD" or null, "day": string or null, "page": integer or null, "volume": string or null, "issue_no": integer or null, "edition": string or null, "bengali_date": string or null}
Rules:
- Read the date only from the header/dateline. Ignore numbers inside article headlines (e.g. "1946-47" in a headline is NOT the date).
- "No." after "Vol." is the ISSUE number, NOT the page number.
- Page numbers are often written in words, e.g. "Page Four" -> 4. Only fill "page" if the word "Page" appears in the header.
- volume is the Roman numeral after "Vol.", e.g. "LXXVIII".
- edition is text like "TOWN EDITION" or "DAK EDITION".
- bengali_date is the Bengali calendar date if printed, e.g. "CHAITRA 18, 1352 B.S."
- If a field is not printed in the header, use null. Do not guess."""

KEYS = ["date", "day", "page", "volume", "issue_no", "edition", "bengali_date"]
PLACEHOLDERS = {"", "...", "…", "null", "none", "n/a", "unknown", "-"}
WEEKDAYS = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}


# ---------------------------------------------------------------- discovery
def find_issues(root):
    """Every folder that directly contains images is one issue."""
    issues = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        imgs = [f for f in filenames if f.lower().endswith(IMG_EXTS)]
        if imgs:
            issues.append((dirpath, sorted(imgs, key=page_sort_key)))
    return issues


def page_sort_key(name):
    m = LABEL_RE.search(name)
    if m:
        return (0, int(m.group(2)), name)
    nums = re.findall(r"\d+", name)
    return (1, int(nums[-1]) if nums else 0, name)


def scraper_label(name):
    m = LABEL_RE.search(name)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def issue_id(root, folder):
    """e.g. data/raw/1946/04_April/07 -> 1946__04_April__07"""
    folder = os.path.abspath(folder)
    base = os.path.abspath("data/raw")
    if not folder.startswith(base + os.sep):
        base = os.path.dirname(os.path.abspath(root))
    return os.path.relpath(folder, base).replace(os.sep, "__")


# ---------------------------------------------------------------- A1 + A2
def page_role(i, n):
    return "front" if i == 0 else ("back" if i == n - 1 and n > 1 else "inside")


def crop_header(path, frac, out_path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    img.crop((0, 0, w, int(h * frac))).save(out_path)


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class Qwen:
    def __init__(self, model_name):
        from mlx_vlm import load
        from mlx_vlm.utils import load_config
        print(f"Loading {model_name} ...")
        self.model, self.processor = load(model_name)
        self.config = load_config(model_name)

    def read(self, image_path):
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template
        prompt = apply_chat_template(self.processor, self.config, PROMPT, num_images=1)
        out = generate(self.model, self.processor, prompt, image=[image_path],
                       max_tokens=250, verbose=False)
        return getattr(out, "text", out)


def clean(parsed):
    rec = {k: (parsed or {}).get(k) for k in KEYS}
    for k, v in rec.items():
        if isinstance(v, str) and v.strip().lower() in PLACEHOLDERS:
            rec[k] = None
    if isinstance(rec["day"], str):
        rec["day"] = rec["day"].strip().capitalize()
        if rec["day"] not in WEEKDAYS:          # e.g. "April 7" when no weekday is printed
            rec["day"] = None
    for k in ("page", "issue_no"):
        try:
            rec[k] = int(rec[k]) if rec[k] is not None else None
        except (TypeError, ValueError):
            rec[k] = None
    if rec["date"]:
        try:
            datetime.strptime(rec["date"], "%Y-%m-%d")
        except (TypeError, ValueError):
            rec["date"] = None
    return rec


def weekday(date_str):
    return datetime.strptime(date_str, "%Y-%m-%d").strftime("%A")


# ---------------------------------------------------------------- one issue
def read_issue(qwen, folder, files, crop_dir):
    """The slow part (A1 + A2). Only this is cached in results/<run>/issues/."""
    n = len(files)
    pages = []
    os.makedirs(crop_dir, exist_ok=True)
    for i, name in enumerate(files):
        t0 = time.time()
        role = page_role(i, n)
        crop_path = os.path.join(crop_dir, os.path.splitext(name)[0] + "_header.png")
        crop_header(os.path.join(folder, name), CROP[role], crop_path)
        raw = qwen.read(crop_path).strip()
        pages.append({"file": name, "position": i + 1, "role": role,
                      "seconds": round(time.time() - t0, 1), "raw": raw})
        rec = clean(parse_json(raw))
        print(f"   p{i+1:02d} [{role:6}] date={rec['date']} day={rec['day']} page={rec['page']} "
              f"vol={rec['volume']} no={rec['issue_no']} ({pages[-1]['seconds']}s)")
    return pages


def consolidate(pages):
    """The consistency layer. Fast, and re-run from the raw readings every time."""
    n = len(pages)
    rows = []
    for p in pages:
        parsed = parse_json(p["raw"])
        rec = clean(parsed)
        rec.update({k: p[k] for k in ("file", "position", "role", "seconds", "raw")})
        rec.update({"parse_ok": parsed is not None, "date_raw": rec["date"],
                    "page_raw": rec["page"], "day_raw": rec["day"], "notes": []})
        rows.append(rec)

    # ---- front page: decided by rule (only it prints Vol./No.), not by Qwen
    for r in rows:
        r["is_front_page"] = (r["volume"] is not None or r["issue_no"] is not None) \
            and r["page"] in (None, 1)
        if r["is_front_page"]:
            r["page"] = 1
    fronts = [r for r in rows if r["is_front_page"]]
    if len(fronts) == 0:
        for r in rows:
            r["notes"].append("no_front_page_in_issue")
    elif len(fronts) > 1:
        for r in fronts:
            r["notes"].append("multiple_front_pages")

    # ---- back page: last page, small masthead, no "Page X" and no Vol./No.
    last = rows[-1]
    last["is_back_page"] = n > 1 and not last["is_front_page"]
    for r in rows[:-1]:
        r["is_back_page"] = False

    # ---- majority date across the issue
    dates = [r["date"] for r in rows if r["date"]]
    issue_date = None
    if dates:
        top, votes = Counter(dates).most_common(1)[0]
        if votes > len(dates) / 2:
            issue_date = top
    for r in rows:
        if issue_date is None:
            r["notes"].append("no_date_majority")
        elif r["date"] is None:
            r["date"] = issue_date
            r["notes"].append("date_filled_from_issue")
        elif r["date"] != issue_date:
            r["date"] = issue_date
            r["notes"].append("date_corrected_from_issue")
        if r["day_raw"] and r["date_raw"]:
            r["weekday_ok"] = weekday(r["date_raw"]).lower() == r["day_raw"].lower()
        else:
            r["weekday_ok"] = None
        if r["date"]:
            r["day"] = weekday(r["date"])           # final day always computed from final date

    # ---- page numbers vs. order
    for r in rows:
        i = r["position"]
        if r["page"] is None:
            r["page"] = i
            r["notes"].append("page_filled_from_order")
        elif r["page"] == 1 and not r["is_front_page"] and i != 1:
            r["page"] = i
            r["notes"].append("page_corrected_from_order")
        elif r["page"] != i:
            r["notes"].append(f"page_order_mismatch(expected {i})")

    # ---- front-page fields: printed ONLY on the front page, so the front page always wins.
    # (Qwen sometimes invents them on inside pages, e.g. issue_no=108, or takes the
    #  running title "THE SUNDAY AMRITA BAZAR PATRIKA" for an edition.) Raw values stay in "raw".
    if len(fronts) == 1:
        for r in rows:
            if r is not fronts[0]:
                for k in ("volume", "issue_no", "edition", "bengali_date"):
                    r[k] = fronts[0][k]

    for r in rows:
        r["is_sunday_edition"] = r["day"] == "Sunday" if r["date"] else None

    return {"issue_date": issue_date, "n_pages": n,
            "issue_no": fronts[0]["issue_no"] if len(fronts) == 1 else None, "pages": rows}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="folder of issue folders, e.g. data/raw/1946/04_April")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--run-name", default=None, help="results/<run-name>/ (default: from input + model)")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--force", action="store_true", help="reprocess issues that are already done")
    args = ap.parse_args()

    in_name = os.path.relpath(os.path.abspath(args.input), os.path.abspath("data/raw")).replace(os.sep, "-")
    model_tag = re.sub(r"[^a-z0-9]+", "-", args.model.split("/")[-1].lower()).strip("-")
    run_name = args.run_name or f"{in_name}_{model_tag}"
    out_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(os.path.join(out_dir, "issues"), exist_ok=True)
    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        json.dump({"input": args.input, "model": args.model, "crop": CROP, "prompt": PROMPT,
                   "started": datetime.now().isoformat(timespec="seconds")}, f, indent=2)

    issues = find_issues(args.input)
    print(f"{len(issues)} issues, {sum(len(f) for _, f in issues)} pages under {args.input}")
    print(f"Results -> {out_dir}\n")

    qwen = None
    t_start = time.time()
    all_issues = []
    for folder, files in issues:
        iid = issue_id(args.input, folder)
        out_json = os.path.join(out_dir, "issues", iid + ".json")
        if os.path.exists(out_json) and not args.force:
            print(f"== {iid}: Qwen readings cached, re-checking only")
            with open(out_json) as f:
                pages = json.load(f)["pages"]
        else:
            if qwen is None:
                qwen = Qwen(args.model)
            print(f"== {iid} ({len(files)} pages)")
            pages = read_issue(qwen, folder, files, os.path.join(out_dir, "header_crops", iid))
            with open(out_json, "w") as f:
                json.dump({"issue": iid, "pages": pages}, f, indent=2)
        res = consolidate(pages)
        res["issue"] = iid
        all_issues.append(res)

    # ---- across issues: issue-number sequence
    # offset = issue_no - day number. One issue per day keeps the offset constant; a day without
    # publication lowers it by one from then on. So the offset can never go UP over time, and an
    # issue that sits between two issues with the SAME offset must share that offset too.
    dated = sorted([x for x in all_issues if x["issue_date"] and x["issue_no"] is not None],
                   key=lambda x: x["issue_date"])
    issue_fixes = {}
    for x in all_issues:
        x["issue_no_raw"] = x.get("issue_no_raw", x["issue_no"])
    def offset(x):
        return x["issue_no"] - datetime.strptime(x["issue_date"], "%Y-%m-%d").toordinal()
    for i, x in enumerate(dated):
        before = [offset(y) for y in dated[:i]]
        after = [offset(y) for y in dated[i + 1:]]
        common = set(before) & set(after)
        if common and offset(x) not in common:
            # the closest agreeing neighbours decide
            target = next(o for o in reversed(before) if o in common)
            new_no = target + datetime.strptime(x["issue_date"], "%Y-%m-%d").toordinal()
            issue_fixes[x["issue"]] = f"issue_no_corrected_from_sequence({x['issue_no']}->{new_no})"
            x["issue_no"] = new_no
            for r in x["pages"]:
                r["issue_no"] = new_no

    cross_flags = dict(issue_fixes)
    for a, b in zip(dated, dated[1:]):
        d_days = (datetime.strptime(b["issue_date"], "%Y-%m-%d")
                  - datetime.strptime(a["issue_date"], "%Y-%m-%d")).days
        d_no = b["issue_no"] - a["issue_no"]
        if d_days == 0:
            cross_flags[b["issue"]] = f"same_date_as({a['issue']})"
        elif (d_no <= 0 or d_no > d_days) and b["issue"] not in cross_flags:
            cross_flags[b["issue"]] = f"issue_no_jump({a['issue_no']}->{b['issue_no']} in {d_days}d)"

    # ---- flatten, evaluate against scraper labels
    rows = []
    for x in sorted(all_issues, key=lambda x: x["issue"]):
        for r in x["pages"]:
            r = dict(r)
            r["issue"] = x["issue"]
            notes = list(r["notes"])
            if x["issue"] in cross_flags:
                notes.append(cross_flags[x["issue"]])
            if not r["parse_ok"]:
                notes.append("no_json")
            if r["weekday_ok"] is False:
                notes.append("weekday_mismatch")
            r["flags"] = ";".join(notes)
            lab_date, lab_page = scraper_label(r["file"])
            r["label_date"], r["label_page"] = lab_date, lab_page
            r["date_match"] = (r["date"] == lab_date) if lab_date else None
            r["page_match"] = (r["page"] == lab_page) if lab_page else None
            rows.append(r)

    cols = ["issue", "file", "position", "role", "date", "day", "page", "is_front_page",
            "is_back_page", "is_sunday_edition", "volume", "issue_no", "edition", "bengali_date",
            "date_raw", "day_raw", "page_raw", "weekday_ok", "flags",
            "label_date", "label_page", "date_match", "page_match", "seconds", "raw"]
    with open(os.path.join(out_dir, "metadata.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(rows, f, indent=2)

    disagree = [r for r in rows if r["date_match"] is False or r["page_match"] is False]
    with open(os.path.join(out_dir, "evaluation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["issue", "file", "label_date", "date", "date_raw",
                                          "label_page", "page", "page_raw", "flags"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(disagree)

    # ---- summary
    labelled = [r for r in rows if r["label_date"]]
    printed_date = [r for r in labelled if r["date_raw"] is not None]
    printed_page = [r for r in labelled if r["page_raw"] is not None]

    def pct(a, b):
        return f"{a}/{b} ({100*a/b:.1f}%)" if b else "n/a"

    lines = [
        f"Run: {run_name}",
        f"Model: {args.model}",
        f"Issues: {len(all_issues)}   Pages: {len(rows)}",
        f"Time this run: {time.time()-t_start:.0f}s",
        "",
        "Compared with the scraper's filename labels:",
        f"  Qwen alone  - date (pages where Qwen read one): "
        f"{pct(sum(r['date_raw'] == r['label_date'] for r in printed_date), len(printed_date))}",
        f"  Qwen alone  - page (pages where Qwen read one): "
        f"{pct(sum(r['page_raw'] == r['label_page'] for r in printed_page), len(printed_page))}",
        f"  Qwen read no date on {len(labelled)-len(printed_date)} pages, "
        f"no page number on {len(labelled)-len(printed_page)} (front/back pages print none)",
        f"  Final       - date:                             "
        f"{pct(sum(bool(r['date_match']) for r in labelled), len(labelled))}",
        f"  Final       - page number:                      "
        f"{pct(sum(bool(r['page_match']) for r in labelled), len(labelled))}",
        "",
        f"Pages where final result disagrees with the label: {len(disagree)} (see evaluation.csv)",
        f"Pages with at least one flag: {sum(bool(r['flags']) for r in rows)}",
        f"Issue numbers corrected from the sequence: {len(issue_fixes)} "
        + (f"({', '.join(issue_fixes[k].split('(')[1].rstrip(')') + ' on ' + k for k in sorted(issue_fixes))})"
           if issue_fixes else ""),
        "(flag counts below are per page: an issue-level flag counts once for every page of that issue)",
    ]
    counts = Counter(fl.split("(")[0] for r in rows for fl in r["flags"].split(";") if fl)
    if counts:
        lines += ["", "Flag counts:"] + [f"  {k}: {v}" for k, v in counts.most_common()]
    summary = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    print("\n" + summary)


if __name__ == "__main__":
    main()
