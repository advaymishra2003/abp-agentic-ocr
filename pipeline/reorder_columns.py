"""
Part 3, post-processing: column-aware line order inside each region.

PaddleOCR returns lines; extract_text.py ordered them top to bottom, left to right. That is
right for a normal paragraph, but a region with two or more columns inside it (an ad with two
text columns, a table, a listing) gets read straight across, interleaving the columns.

This script re-orders the saved lines (no OCR is re-run):
  1. lines wider than SPAN of the region width are "spanning" lines (a heading across columns);
     they split the region into horizontal bands
  2. inside each band, the x-ranges of the other lines are merged; separate groups divided by a
     gutter of at least GUTTER px are columns (each needs at least MIN_LINES lines)
  3. each column is read top to bottom, columns left to right, bands top to bottom
A region where no columns are found keeps exactly its old order.

Standard library only. Run from the project root (any Python 3 environment):
    python pipeline/reorder_columns.py results/1946-04_April_layout_text
It rewrites text/<issue>/<page>.json and .txt and regions.jsonl in place (idempotent), and
keeps the previous text of each changed region in "text_rowwise".
"""
import json
import os
import re
import sys

SPAN = 0.60       # a line wider than this share of the region is a spanning line
GUTTER = 10       # minimum empty gap (px) between two columns
MIN_LINES = 4     # a column needs at least this many separate rows
MIN_COL_W = 0.25  # and must be at least this share of the region width
GROUPS = {"advertisement", "paragraph", "caption"}   # tables keep row order: name + value stay together


def centre_y(l):
    return (l["box"][1] + l["box"][3]) / 2


def rowwise(lines):
    """The original order: rows top to bottom (centres within half a line height), left to right."""
    lines = sorted(lines, key=centre_y)
    rows, cur = [], []
    for ln in lines:
        if cur:
            hs = sorted(l["box"][3] - l["box"][1] for l in cur)
            h = hs[len(hs) // 2]
            cc = sum(centre_y(l) for l in cur) / len(cur)
            if abs(centre_y(ln) - cc) > 0.5 * h:
                rows.append(cur)
                cur = []
        cur.append(ln)
    if cur:
        rows.append(cur)
    return [l for row in rows for l in sorted(row, key=lambda l: l["box"][0])]


def columns(lines, region_w):
    """Split lines into column groups by gutters in their x-ranges; [] if not multi-column."""
    spans = sorted((l["box"][0], l["box"][2], i) for i, l in enumerate(lines))
    groups, cur, right = [], [], None
    for x0, x1, i in spans:
        if cur and x0 > right + GUTTER:
            groups.append(cur)
            cur, right = [], None
        cur.append(i)
        right = x1 if right is None else max(right, x1)
    if cur:
        groups.append(cur)
    if len(groups) < 2:
        return []
    cols = [[lines[i] for i in g] for g in groups]
    # each column must hold MIN_LINES separate ROWS (not pieces of one split line) ...
    for col in cols:
        if len(rowwise_rows(col)) < MIN_LINES:
            return []
        if max(l["box"][2] for l in col) - min(l["box"][0] for l in col) < MIN_COL_W * region_w:
            return []
    # ... and neighbouring columns must sit side by side (overlap vertically by half the shorter one)
    for a, b in zip(cols, cols[1:]):
        a0, a1 = min(l["box"][1] for l in a), max(l["box"][3] for l in a)
        b0, b1 = min(l["box"][1] for l in b), max(l["box"][3] for l in b)
        if max(0, min(a1, b1) - max(a0, b0)) < 0.5 * min(a1 - a0, b1 - b0):
            return []
    return cols


def rowwise_rows(lines):
    """Number the rows in a set of lines (same grouping as rowwise)."""
    lines = sorted(lines, key=centre_y)
    rows, cur = [], []
    for ln in lines:
        if cur:
            hs = sorted(l["box"][3] - l["box"][1] for l in cur)
            if abs(centre_y(ln) - sum(centre_y(l) for l in cur) / len(cur)) > 0.5 * hs[len(hs) // 2]:
                rows.append(cur)
                cur = []
        cur.append(ln)
    if cur:
        rows.append(cur)
    return rows


def column_order(lines, region_w):
    """Return the re-ordered lines, or the SAME list (original order kept) if no columns are found."""
    if len(lines) < 2 * MIN_LINES:
        return lines
    # a normal paragraph is mostly full-width lines: leave it exactly as it was
    if sum(1 for l in lines if l["box"][2] - l["box"][0] > SPAN * region_w) > 0.5 * len(lines):
        return lines
    pos = {id(l): i for i, l in enumerate(lines)}          # original reading position
    bands, cur = [], []
    for ln in sorted(lines, key=centre_y):
        if ln["box"][2] - ln["box"][0] > SPAN * region_w:
            if cur:
                bands.append(("body", cur))
                cur = []
            bands.append(("span", [ln]))
        else:
            cur.append(ln)
    if cur:
        bands.append(("body", cur))
    out, found = [], False
    for kind, ls in bands:
        cols = columns(ls, region_w) if kind == "body" else []
        if cols:
            found = True
            for col in cols:
                out += sorted(col, key=lambda l: pos[id(l)])   # each column in its original order
        else:
            out += sorted(ls, key=lambda l: pos[id(l)])
    return out if found else lines


def join_text(lines):
    text = ""
    for ln in lines:
        t = ln["text"].strip()
        if not t:
            continue
        if text.endswith("-") and t[:1].islower():
            text = text[:-1] + t
        else:
            text = f"{text} {t}" if text else t
    return re.sub(r"\s+", " ", text).strip()


def main():
    run = sys.argv[1]
    tdir = os.path.join(run, "text")
    changed_regions = changed_pages = total = 0
    pages = []
    for iid in sorted(os.listdir(tdir)):
        for fn in sorted(os.listdir(os.path.join(tdir, iid))):
            if fn.endswith(".json"):
                pages.append((iid, os.path.join(tdir, iid, fn)))
    for iid, path in pages:
        with open(path) as f:
            page = json.load(f)
        page_changed = False
        for r in page["regions"]:
            if not r.get("lines") or r["group"] not in GROUPS:
                continue
            total += 1
            new = column_order(r["lines"], r["box"][2] - r["box"][0])
            new_text = join_text(new)
            if new_text != r["text"]:
                r.setdefault("text_rowwise", r["text"])
                r["lines"], r["text"] = new, new_text
                r["column_ordered"] = True
                changed_regions += 1
                page_changed = True
        if page_changed:
            changed_pages += 1
            with open(path, "w") as f:
                json.dump(page, f, indent=1)
        m = page["metadata"]
        with open(path[:-5] + ".txt", "w") as f:
            f.write(f"# {page['file']}  date={m.get('date')} page={m.get('page')} issue_no={m.get('issue_no')}\n\n")
            for r in page["regions"]:
                if r.get("text"):
                    f.write(f"[{r['id']} {r['group']}] {r['text']}\n\n")

    # rebuild regions.jsonl from the page files
    n = 0
    with open(os.path.join(run, "regions.jsonl"), "w") as f:
        for iid, path in pages:
            with open(path) as g:
                page = json.load(g)
            stem = os.path.splitext(os.path.basename(path))[0]
            for r in page["regions"]:
                if not r.get("text"):
                    continue
                f.write(json.dumps({
                    "region_id": f"{stem}_{r['id']}", "issue": iid, "file": page["file"], **page["metadata"],
                    "group": r["group"], "source_label": r["source_label"], "layout_conf": r["conf"],
                    "box": r["box"], "ocr_score": r["ocr_score"], "n_lines": len(r["lines"]),
                    "column_ordered": bool(r.get("column_ordered")), "text": r["text"]}, ensure_ascii=False) + "\n")
                n += 1
    print(f"{len(pages)} pages, {total} regions with lines: {changed_regions} re-ordered on {changed_pages} pages. "
          f"regions.jsonl rebuilt ({n} records).")


if __name__ == "__main__":
    main()
