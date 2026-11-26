"""
Part 3, step 2: OCR of the layout regions with PaddleOCR, joined with the Part 2 metadata.

For every region the layout step marked `ocr: true`:
  - crop it from the page (with a few pixels of padding)
  - cut tall regions (e.g. a full classifieds column) into overlapping slices, because PaddleOCR
    shrinks any image whose longest side is over 960 px, which makes small print unreadable
  - read the lines with PaddleOCR (English), put them back in page coordinates, drop lines read
    twice in a slice overlap, order them top to bottom, and join them into the region's text
    (words split by a line-end hyphen are re-joined)
  - attach date, day, page, issue number, volume, edition and Bengali date from Part 2

Run in the `abp-paddle` conda env, from the project root:
    python pipeline/extract_text.py results/1946-04_April_layout \
        --metadata results/1946-04_April_qwen3-vl-4b-instruct-4bit/metadata.csv
Options:
    --run-name NAME          output folder name (default: <layout run>_text)
    --issues 1946__04_April__01,...   only these issues (for a quick test)
    --limit-pages N          stop after N pages (for a quick test)
    --force                  redo pages already done

Outputs (results/<run>/):
    text/<issue>/<page>.json    every region with its lines, scores and joined text
    text/<issue>/<page>.txt     the page's text, region by region, for reading
    regions.jsonl               one line per region + metadata: the input for the vector database
    text_summary.csv            per page: regions, lines, mean confidence, seconds
"""
import argparse
import csv
import json
import os
import re
import time

import numpy as np
from PIL import Image

PAD = 6               # pixels of margin around each region crop
SLICE_H = 900         # tall regions are read in slices of this height ...
OVERLAP = 120         # ... overlapping by this much, so no line is cut in half
MIN_SIDE = 12         # regions thinner than this are skipped (nothing readable)
PAGE_DET_SIDE = 2560  # page mode: longest side detection may use (pages are 2420 px tall)
META_KEYS = ["date", "day", "page", "issue_no", "volume", "edition", "bengali_date", "is_sunday_edition"]


# ------------------------------------------------------------ OCR engine
class Reader:
    def __init__(self, lang, ocr_version, det_model=None, rec_model=None, page_mode=False, rec_batch=16):
        from paddleocr import PaddleOCR
        kw = dict(use_doc_orientation_classify=False, use_doc_unwarping=False,
                  use_textline_orientation=False, text_recognition_batch_size=rec_batch)
        if page_mode:
            # a whole page is ~1714 x 2420 px: do not let detection shrink it to 960 px
            kw["text_det_limit_side_len"] = PAGE_DET_SIDE
            kw["text_det_limit_type"] = "max"
        if det_model or rec_model:
            # explicit models: lang / ocr_version would pick their own models, so leave them out
            if det_model:
                kw["text_detection_model_name"] = det_model
            if rec_model:
                kw["text_recognition_model_name"] = rec_model
        else:
            kw["lang"] = lang
            if ocr_version:
                kw["ocr_version"] = ocr_version
        print(f"Loading PaddleOCR ({kw}) ...")
        self.ocr = PaddleOCR(**kw)

    def read(self, crops):
        """crops: list of RGB numpy arrays -> list of [(poly, text, score), ...]"""
        out = []
        for res in self.ocr.predict(crops):
            r = res if isinstance(res, dict) else getattr(res, "json", {}).get("res", res)
            try:
                texts, scores, polys = r["rec_texts"], r["rec_scores"], r["rec_polys"]
            except (KeyError, TypeError):
                texts, scores, polys = [], [], []
            out.append([(np.asarray(p).tolist(), t, float(s)) for p, t, s in zip(polys, texts, scores)])
        return out


# ------------------------------------------------------------ geometry and text
def slices(h):
    """Top offsets of the slices a region of height h is read in."""
    if h <= SLICE_H:
        return [0]
    tops, y = [], 0
    while True:
        tops.append(y)
        if y + SLICE_H >= h:
            return tops
        y += SLICE_H - OVERLAP


def line_box(poly, dx, dy):
    xs = [p[0] + dx for p in poly]
    ys = [p[1] + dy for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


def overlap_1d(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def dedupe_lines(lines):
    """Lines read twice in a slice overlap: same text (or one inside the other) at the same place."""
    kept = []
    for ln in sorted(lines, key=lambda l: -l["score"]):
        b = ln["box"]
        dup = False
        for k in kept:
            kb = k["box"]
            h = min(b[3] - b[1], kb[3] - kb[1])
            if h > 0 and overlap_1d(b[1], b[3], kb[1], kb[3]) > 0.6 * h \
                    and overlap_1d(b[0], b[2], kb[0], kb[2]) > 0.5 * min(b[2] - b[0], kb[2] - kb[0]):
                dup = True
                break
        if not dup:
            kept.append(ln)
    return kept


def order_lines(lines):
    """Top to bottom; lines whose centres are within half a line height are one row, left to right."""
    lines = sorted(lines, key=lambda l: (l["box"][1] + l["box"][3]) / 2)
    rows, cur = [], []
    for ln in lines:
        c = (ln["box"][1] + ln["box"][3]) / 2
        if cur:
            h = np.median([l["box"][3] - l["box"][1] for l in cur])
            cc = np.mean([(l["box"][1] + l["box"][3]) / 2 for l in cur])
            if abs(c - cc) > 0.5 * h:
                rows.append(cur)
                cur = []
        cur.append(ln)
    if cur:
        rows.append(cur)
    return [l for row in rows for l in sorted(row, key=lambda l: l["box"][0])]


def join_text(lines):
    text = ""
    for ln in lines:
        t = ln["text"].strip()
        if not t:
            continue
        if text.endswith("-") and t[:1].islower():
            text = text[:-1] + t                # "contin-" + "ued" -> "continued"
        else:
            text = f"{text} {t}" if text else t
    return re.sub(r"\s+", " ", text).strip()


# ------------------------------------------------------------ metadata from Part 2
def load_metadata(path):
    meta = {}
    if not path:
        return meta
    with open(path) as f:
        for row in csv.DictReader(f):
            m = {k: row.get(k) or None for k in META_KEYS}
            for k in ("page", "issue_no"):
                m[k] = int(m[k]) if m[k] else None
            m["is_sunday_edition"] = (m["is_sunday_edition"] == "True") if m["is_sunday_edition"] else None
            meta[row["file"]] = m
    return meta


# ------------------------------------------------------------ one page
def ocr_page(reader, rec):
    image = Image.open(rec["image"]).convert("RGB")
    W, H = image.size
    jobs, crops = [], []          # one job per slice: (region index, dx, dy)
    for i, r in enumerate(rec["regions"]):
        if not r.get("ocr"):
            continue
        x1, y1, x2, y2 = r["box"]
        x1, y1 = max(0, int(x1) - PAD), max(0, int(y1) - PAD)
        x2, y2 = min(W, int(x2) + PAD), min(H, int(y2) + PAD)
        if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
            continue
        for top in slices(y2 - y1):
            bottom = min(y2, y1 + top + SLICE_H)
            crops.append(np.array(image.crop((x1, y1 + top, x2, bottom))))
            jobs.append((i, x1, y1 + top))
    results = reader.read(crops) if crops else []

    per_region = {}
    for (i, dx, dy), lines in zip(jobs, results):
        for poly, text, score in lines:
            per_region.setdefault(i, []).append({"box": [round(v, 1) for v in line_box(poly, dx, dy)],
                                                 "text": text, "score": round(score, 4)})
    out = []
    for i, r in enumerate(rec["regions"]):
        r = dict(r)
        if r.get("ocr"):
            lines = order_lines(dedupe_lines(per_region.get(i, [])))
            r["lines"] = lines
            r["text"] = join_text(lines)
            r["ocr_score"] = round(float(np.mean([l["score"] for l in lines])), 4) if lines else None
            r["slices"] = sum(1 for j in jobs if j[0] == i)
        out.append(r)
    return out


def ocr_page_whole(reader, rec):
    """Page mode: detect + read every line of the page in ONE call, then give each line to the
    OCR region its centre falls in (the smallest one, if regions overlap). Lines outside every
    OCR region (masthead, images, gutters) are counted but not kept."""
    image = Image.open(rec["image"]).convert("RGB")
    lines = reader.read([np.array(image)])[0]
    targets = [(i, r) for i, r in enumerate(rec["regions"]) if r.get("ocr")]
    per_region, unassigned = {}, 0
    for poly, text, score in lines:
        b = line_box(poly, 0, 0)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hits = [(i, r) for i, r in targets
                if r["box"][0] - PAD <= cx <= r["box"][2] + PAD and r["box"][1] - PAD <= cy <= r["box"][3] + PAD]
        if not hits:
            unassigned += 1
            continue
        i, _ = min(hits, key=lambda h: (h[1]["box"][2] - h[1]["box"][0]) * (h[1]["box"][3] - h[1]["box"][1]))
        per_region.setdefault(i, []).append({"box": [round(v, 1) for v in b], "text": text, "score": round(score, 4)})
    out = []
    for i, r in enumerate(rec["regions"]):
        r = dict(r)
        if r.get("ocr"):
            ls = order_lines(per_region.get(i, []))
            r["lines"] = ls
            r["text"] = join_text(ls)
            r["ocr_score"] = round(float(np.mean([l["score"] for l in ls])), 4) if ls else None
            r["slices"] = 0
        out.append(r)
    return out, {"page_lines": len(lines), "unassigned_lines": unassigned}


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout_run", help="e.g. results/1946-04_April_layout")
    ap.add_argument("--metadata", default=None, help="Part 2 metadata.csv")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--ocr-version", default=None, help="e.g. PP-OCRv5 (default: PaddleOCR's own default)")
    ap.add_argument("--mode", choices=["region", "page"], default="region",
                    help="region: one OCR call per region; page: one call per page, lines assigned to regions")
    ap.add_argument("--rec-batch", type=int, default=16, help="lines recognised per batch")
    ap.add_argument("--det-model", default=None, help="e.g. PP-OCRv5_mobile_det")
    ap.add_argument("--rec-model", default=None, help="e.g. en_PP-OCRv5_mobile_rec")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--issues", default=None)
    ap.add_argument("--limit-pages", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    layout_dir = os.path.join(args.layout_run, "layout")
    run = args.run_name or os.path.basename(os.path.normpath(args.layout_run)) + "_text"
    out = os.path.join(os.path.dirname(os.path.normpath(args.layout_run)), run)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "text_config.json"), "w") as f:
        json.dump({**vars(args), "pad": PAD, "slice_h": SLICE_H, "overlap": OVERLAP}, f, indent=2)
    meta = load_metadata(args.metadata)
    if args.metadata:
        print(f"Part 2 metadata for {len(meta)} pages from {args.metadata}")
    else:
        print("No --metadata given: regions will carry no date / page / issue fields")

    wanted = set(args.issues.split(",")) if args.issues else None
    pages = []
    for iid in sorted(os.listdir(layout_dir)):
        if wanted and iid not in wanted:
            continue
        for fn in sorted(os.listdir(os.path.join(layout_dir, iid))):
            if fn.endswith(".json"):
                pages.append((iid, os.path.join(layout_dir, iid, fn)))
    if args.limit_pages:
        pages = pages[:args.limit_pages]
    print(f"{len(pages)} pages -> {out}")

    reader, summary, t_all = None, [], time.time()
    for iid, path in pages:
        with open(path) as f:
            rec = json.load(f)
        stem = os.path.splitext(rec["file"])[0]
        tdir = os.path.join(out, "text", iid)
        os.makedirs(tdir, exist_ok=True)
        tpath = os.path.join(tdir, stem + ".json")
        if os.path.exists(tpath) and not args.force:
            with open(tpath) as f:
                page = json.load(f)
            print(f"   {rec['file']}: done, skipping")
        else:
            if reader is None:
                reader = Reader(args.lang, args.ocr_version, args.det_model, args.rec_model,
                                page_mode=args.mode == "page", rec_batch=args.rec_batch)
            t0 = time.time()
            extra = {}
            if args.mode == "page":
                regions, extra = ocr_page_whole(reader, rec)
            else:
                regions = ocr_page(reader, rec)
            page = {"issue": iid, "file": rec["file"], "image": rec["image"], "mode": args.mode,
                    "metadata": meta.get(rec["file"], {}), "seconds": round(time.time() - t0, 1),
                    **extra, "regions": regions}
            with open(tpath, "w") as f:
                json.dump(page, f, indent=1)
            m = page["metadata"]
            with open(os.path.join(tdir, stem + ".txt"), "w") as f:
                f.write(f"# {rec['file']}  date={m.get('date')} page={m.get('page')} issue_no={m.get('issue_no')}\n\n")
                for r in regions:
                    if r.get("text"):
                        f.write(f"[{r['id']} {r['group']}] {r['text']}\n\n")
            done = [r for r in regions if r.get("ocr")]
            n_lines = sum(len(r.get("lines", [])) for r in done)
            note = f", {extra['unassigned_lines']} of {extra['page_lines']} page lines outside OCR regions" if extra else ""
            print(f"   {rec['file']}: {len(done)} regions, {n_lines} lines ({page['seconds']}s){note}")
        done = [r for r in page["regions"] if r.get("ocr")]
        scores = [l["score"] for r in done for l in r.get("lines", [])]
        summary.append({"issue": iid, "file": page["file"], "seconds": page["seconds"],
                        "regions_ocr": len(done),
                        "regions_empty": sum(1 for r in done if not r.get("text")),
                        "lines": len(scores),
                        "chars": sum(len(r.get("text") or "") for r in done),
                        "mean_line_score": round(float(np.mean(scores)), 4) if scores else None,
                        "low_score_lines": sum(1 for s in scores if s < 0.80)})

    # ---- regions.jsonl: everything from scratch, so it always matches the page files
    n = 0
    with open(os.path.join(out, "regions.jsonl"), "w") as f:
        for iid, path in pages:
            stem = os.path.splitext(os.path.basename(path))[0]
            with open(os.path.join(out, "text", iid, stem + ".json")) as g:
                page = json.load(g)
            for r in page["regions"]:
                if not r.get("text"):
                    continue
                f.write(json.dumps({
                    "region_id": f"{stem}_{r['id']}", "issue": iid, "file": page["file"],
                    **page["metadata"],
                    "group": r["group"], "source_label": r["source_label"], "layout_conf": r["conf"],
                    "box": r["box"], "ocr_score": r["ocr_score"], "n_lines": len(r["lines"]),
                    "text": r["text"]}, ensure_ascii=False) + "\n")
                n += 1
    with open(os.path.join(out, "text_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()) if summary else ["file"])
        w.writeheader()
        w.writerows(summary)

    secs = [s["seconds"] for s in summary]
    all_scores = [s["mean_line_score"] for s in summary if s["mean_line_score"] is not None]
    print(f"\nDone: {len(summary)} pages, {n} regions with text, "
          f"{sum(s['lines'] for s in summary)} lines, {sum(s['regions_empty'] for s in summary)} regions with no text.")
    print(f"Mean line confidence {np.mean(all_scores):.3f}. "
          f"Avg {np.mean(secs):.1f}s/page, this run {time.time()-t_all:.0f}s.")
    print(f"Read a page: {os.path.join(out, 'text', pages[0][0]) if pages else out}/<page>.txt")


if __name__ == "__main__":
    main()
