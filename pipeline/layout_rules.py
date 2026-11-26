"""
Cleanup rules for IndicDLP layout detections (Part 3).

The fused output of IndicDLP Live Layout Studio (YOLOv10x + DocLayout-YOLO, multi-scale WBF)
has four problems for OCR, seen on the April 1946 pages:
  1. the same region appears 2-3 times under different classes (WBF fuses per class)
  2. a low-confidence box sometimes wraps higher-confidence boxes (text would be read twice)
  3. page furniture (masthead, dateline, folio, page number) is grouped as "paragraph"
  4. the ruler / colour chart at the foot of every scan is detected as a figure
This module turns raw detections into clean regions, each read once.
Pure Python (no model imports), so it can be tested on the app's JSON exports.
"""

# What each IndicDLP class becomes for this project.
FURNITURE = {"header", "footer", "page-number", "folio", "flag"}   # metadata comes from Part 2
IMAGE = {"figure", "formula"}                                      # no text to read
GROUP = {
    "headline": "headline",
    "sub-headline": "subtitle", "subsub-headline": "subtitle", "chapter-title": "subtitle",
    "section-title": "subtitle", "sub-section-title": "subtitle", "subsub-section-title": "subtitle",
    "figure-caption": "caption", "table-caption": "caption",
    "advertisement": "advertisement",
    "table": "table",
    "jumpline": "jumpline",            # "(Continued on page 7)": needed later for linking
    "dateline": "dateline",            # story datelines such as "BOMBAY, Mar. 31."
}
TEXT_GROUPS = {"headline", "subtitle", "paragraph", "caption", "advertisement", "table", "jumpline", "dateline"}

DUP_IOU = 0.80          # two boxes this similar are the same region
CONTAIN = 0.85          # share of a box's area inside another box to count as "inside"
TOP_BAND = 0.12         # a dateline this high on the page is the page's own dateline (furniture)
FOOT_BAND = 0.96        # anything starting this low is the ruler / colour chart


def group_of(source_label, box, page_h):
    if source_label in FURNITURE:
        return "furniture"
    if source_label in IMAGE:
        return "image"
    if source_label == "dateline" and box[1] < TOP_BAND * page_h:
        return "furniture"
    return GROUP.get(source_label, "paragraph")


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def iou(a, b):
    i = inter(a, b)
    u = area(a) + area(b) - i
    return i / u if u else 0.0


def inside(small, big):
    """Share of `small` that lies inside `big`."""
    a = area(small)
    return inter(small, big) / a if a else 0.0


def reading_order(regions):
    # Same heuristic as the app (40 px bands, then left to right). Interleaves columns;
    # a column-aware order is a Part 4 task.
    return sorted(regions, key=lambda r: (round(r["box"][1] / 40), r["box"][0]))


def clean(dets, page_w, page_h, ocr_ads=True):
    """dets: [{box:[x1,y1,x2,y2], conf, source_label}] -> (regions, stats)."""
    stats = {"raw": len(dets), "foot_strip": 0, "duplicates": 0, "wrappers": 0, "contained": 0}

    regs = []
    for d in dets:
        b = [float(v) for v in d["box"]]
        if b[1] > FOOT_BAND * page_h:
            stats["foot_strip"] += 1
            continue
        regs.append({"box": b, "conf": float(d["conf"]), "source_label": d["source_label"],
                     "group": group_of(d["source_label"], b, page_h), "alt_labels": []})

    # 1. duplicates: near-identical boxes -> keep the most confident, remember the other labels
    regs.sort(key=lambda r: -r["conf"])
    kept = []
    for r in regs:
        twin = next((k for k in kept if iou(k["box"], r["box"]) >= DUP_IOU), None)
        if twin is None:
            kept.append(r)
        else:
            twin["alt_labels"].append(f"{r['source_label']}:{r['conf']:.2f}")
            stats["duplicates"] += 1
    regs = kept

    # 2. wrappers: a box that contains a MORE confident box is a weak guess -> drop it
    drop = set()
    for i, big in enumerate(regs):
        for j, small in enumerate(regs):
            if i != j and small["conf"] > big["conf"] and inside(small["box"], big["box"]) >= CONTAIN \
                    and area(small["box"]) < area(big["box"]):
                drop.add(i)
                break
    stats["wrappers"] = len(drop)
    regs = [r for i, r in enumerate(regs) if i not in drop]

    # 3. contained: a less confident box inside a kept box would be read twice -> drop it
    drop = set()
    for i, small in enumerate(regs):
        for j, big in enumerate(regs):
            if i != j and inside(small["box"], big["box"]) >= CONTAIN and area(small["box"]) < area(big["box"]) \
                    and big["group"] not in ("furniture", "image"):
                drop.add(i)
                break
    stats["contained"] = len(drop)
    regs = [r for i, r in enumerate(regs) if i not in drop]

    regs = reading_order(regs)
    for n, r in enumerate(regs, start=1):
        r["id"] = f"r{n:03d}"
        r["box"] = [round(v, 1) for v in r["box"]]
        r["conf"] = round(r["conf"], 4)
        r["ocr"] = r["group"] in TEXT_GROUPS and (ocr_ads or r["group"] != "advertisement")
    stats["regions"] = len(regs)
    stats["to_ocr"] = sum(r["ocr"] for r in regs)
    return regs, stats
