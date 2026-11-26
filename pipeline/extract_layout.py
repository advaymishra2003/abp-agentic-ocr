"""
Part 3, step 1: layout detection for Amrita Bazar Patrika, in batch.

Runs the same detectors, settings and fusion as IndicDLP Live Layout Studio
(https://github.com/Matrix4576/IndicDLP-Live-Layout-Studio, app.py: predict_once / fuse / run_model),
without the Streamlit interface, over a folder of issues:
  YOLOv10x + DocLayout-YOLO (IndicDLP checkpoints), each at 1024 and 1280 px,
  scales fused with WBF (IoU 0.60), models fused with WBF (IoU 0.55).
Then layout_rules.clean() removes duplicates, wrapper boxes and the ruler, and marks
which regions get OCR'd in step 2.

Run in the `abp-layout` conda env, from the project root:
    python pipeline/extract_layout.py data/raw/1946/04_April
Options:
    --weights-dir external/IndicDLP-Live-Layout-Studio/weights   (default)
    --device cpu | mps        (default cpu, as in the app; mps = the M1 GPU, try it)
    --no-boost                one scale per model (about 2x faster)
    --models yolov10x         one model only
    --skip-ads                do not mark advertisements for OCR
    --force                   redo pages already done

Outputs: results/<run>/layout/<issue>/<page>.json  (raw fused detections + clean regions)
         results/<run>/layout_previews/<issue>/<page>.jpg  (what was found, for checking by eye)
         results/<run>/layout_summary.csv
"""
import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout_rules import clean  # noqa: E402

IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
MODELS = {
    "yolov10x": ("md2_PT_indicdlp_FT.pt", "yolo", 64280114),
    "doclayout": ("doclayout_yolo_indicdlp.pt", "doclayout", 161475350),
}
# Class order used by the app's fusion (both checkpoints share the IndicDLP 42-class schema).
CLASS_NAMES = [
    "advertisement", "answer", "author", "chapter-title", "contact-info", "dateline", "figure", "figure-caption",
    "first-level-question", "flag", "folio", "footer", "footnote", "formula", "header", "headline", "index", "jumpline",
    "options", "ordered-list", "page-number", "paragraph", "placeholder-text", "quote", "reference",
    "second-level-question", "section-title", "sidebar", "sub-headline", "sub-ordered-list", "sub-section-title",
    "subsub-ordered-list", "subsub-section-title", "sub-unordered-list", "subsub-headline", "subsub-unordered-list",
    "table", "table-caption", "table-of-contents", "third-level-question", "unordered-list", "website-link",
]
CLS_INDEX = {n: i for i, n in enumerate(CLASS_NAMES)}
COLOURS = {"headline": "#16a34a", "subtitle": "#ea580c", "paragraph": "#2563eb", "caption": "#0891b2",
           "advertisement": "#a16207", "table": "#7c3aed", "image": "#64748b", "furniture": "#dc2626",
           "dateline": "#db2777", "jumpline": "#db2777"}


# ------------------------------------------------------------ models (as in app.py)
def load_models(names, weights_dir):
    models = {}
    for key in names:
        file, kind, size = MODELS[key]
        path = os.path.join(weights_dir, file)
        if not os.path.exists(path) or os.path.getsize(path) < size:
            sys.exit(f"Missing or incomplete weights: {path}")
        if kind == "yolo":
            from ultralytics import YOLO
            models[key] = YOLO(path)
        else:
            from doclayout_yolo import YOLOv10
            models[key] = YOLOv10(path)
    return models


def predict_once(model, image, conf, iou, imgsz, device):
    bgr = np.ascontiguousarray(np.array(image)[:, :, ::-1])      # ultralytics expects BGR arrays
    res = list(model.predict(bgr, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False))[0]
    names = res.names
    dets = []
    for (x1, y1, x2, y2), c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
        label = names[int(k)]
        dets.append({"box": [x1, y1, x2, y2], "conf": float(c), "source_label": label})
    return dets


def fuse(det_lists, size, conf, iou_thr):
    """Weighted Boxes Fusion, per class (the app's fuse()). Classes keyed by NAME, so the
    two checkpoints cannot be mixed up even if their class indices differed."""
    from ensemble_boxes import weighted_boxes_fusion
    w, h = size
    boxes, scores, labels = [], [], []
    for dets in det_lists:
        boxes.append([[min(max(v / s, 0.0), 1.0) for v, s in zip(d["box"], (w, h, w, h))] for d in dets] or [[0, 0, 0, 0]])
        scores.append([d["conf"] for d in dets] or [0.0])
        labels.append([CLS_INDEX[d["source_label"]] for d in dets] or [0])
    fb, fs, fl = weighted_boxes_fusion(boxes, scores, labels, iou_thr=iou_thr, skip_box_thr=conf, conf_type="max")
    return [{"box": [x1 * w, y1 * h, x2 * w, y2 * h], "conf": float(s), "source_label": CLASS_NAMES[int(k)]}
            for (x1, y1, x2, y2), s, k in zip(fb, fs, fl)]


def detect(models, image, args):
    per_model = []
    for key, model in models.items():
        scales = [args.imgsz] + ([] if args.no_boost else [1280 if args.imgsz < 1280 else 1024])
        passes = [predict_once(model, image, args.conf, args.iou, s, args.device) for s in scales]
        per_model.append(fuse(passes, image.size, args.conf, 0.60) if len(passes) > 1 else passes[0])
    return fuse(per_model, image.size, args.conf, 0.55) if len(per_model) > 1 else per_model[0]


# ------------------------------------------------------------ helpers
def page_sort_key(name):
    m = re.search(r"_page(\d+)", name)
    return (int(m.group(1)) if m else 10**6, name)


def find_issues(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        imgs = sorted((f for f in filenames if f.lower().endswith(IMG_EXTS)), key=page_sort_key)
        if imgs:
            yield dirpath, imgs


def issue_id(folder):
    folder = os.path.abspath(folder)
    base = os.path.abspath("data/raw")
    rel = os.path.relpath(folder, base) if folder.startswith(base + os.sep) else os.path.basename(folder)
    return rel.replace(os.sep, "__")


def preview(image, regions, out_path):
    im = image.copy()
    d = ImageDraw.Draw(im)
    for r in regions:
        c = COLOURS.get(r["group"], "#000000")
        d.rectangle(r["box"], outline=c, width=5 if r["ocr"] else 2)
        d.text((r["box"][0] + 4, r["box"][1] + 2), f"{r['id']} {r['group']}", fill=c)
    im.thumbnail((1400, 2000))
    im.save(out_path, quality=85)


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--weights-dir", default="external/IndicDLP-Live-Layout-Studio/weights")
    ap.add_argument("--models", default="yolov10x,doclayout")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.70)
    ap.add_argument("--no-boost", action="store_true")
    ap.add_argument("--skip-ads", action="store_true")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    names = [m.strip() for m in args.models.split(",") if m.strip()]
    in_name = os.path.relpath(os.path.abspath(args.input), os.path.abspath("data/raw")).replace(os.sep, "-")
    run = args.run_name or f"{in_name}_layout"
    out = os.path.join(args.results_dir, run)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "layout_config.json"), "w") as f:
        json.dump({**vars(args), "models": names}, f, indent=2)

    issues = list(find_issues(args.input))
    total = sum(len(f) for _, f in issues)
    print(f"{len(issues)} issues, {total} pages -> {out}")
    models = None
    rows, t_all = [], time.time()
    for folder, files in issues:
        iid = issue_id(folder)
        jdir = os.path.join(out, "layout", iid)
        pdir = os.path.join(out, "layout_previews", iid)
        os.makedirs(jdir, exist_ok=True)
        os.makedirs(pdir, exist_ok=True)
        print(f"== {iid} ({len(files)} pages)")
        for name in files:
            stem = os.path.splitext(name)[0]
            jpath = os.path.join(jdir, stem + ".json")
            if os.path.exists(jpath) and not args.force:
                with open(jpath) as f:
                    rec = json.load(f)
                print(f"   {name}: done, skipping")
            else:
                if models is None:
                    print(f"Loading {', '.join(names)} on {args.device} ...")
                    models = load_models(names, args.weights_dir)
                image = Image.open(os.path.join(folder, name)).convert("RGB")
                t0 = time.time()
                raw = detect(models, image, args)
                regions, stats = clean(raw, *image.size, ocr_ads=not args.skip_ads)
                rec = {"issue": iid, "file": name, "image": os.path.join(folder, name),
                       "size": list(image.size), "seconds": round(time.time() - t0, 1),
                       "stats": stats, "regions": regions,
                       "raw": [{**d, "box": [round(v, 1) for v in d["box"]], "conf": round(d["conf"], 4)} for d in raw]}
                with open(jpath, "w") as f:
                    json.dump(rec, f, indent=1)
                preview(image, regions, os.path.join(pdir, stem + ".jpg"))
                s = rec["stats"]
                print(f"   {name}: {s['raw']} raw -> {s['regions']} regions, {s['to_ocr']} to OCR ({rec['seconds']}s)")
            groups = {}
            for r in rec["regions"]:
                groups[r["group"]] = groups.get(r["group"], 0) + 1
            rows.append({"issue": iid, "file": name, "seconds": rec["seconds"], **rec["stats"], **groups})

    cols = ["issue", "file", "seconds", "raw", "foot_strip", "duplicates", "wrappers", "contained", "regions",
            "to_ocr", "headline", "subtitle", "paragraph", "caption", "dateline", "jumpline", "table",
            "advertisement", "image", "furniture"]
    with open(os.path.join(out, "layout_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", restval=0)
        w.writeheader()
        w.writerows(rows)
    secs = [r["seconds"] for r in rows]
    print(f"\nDone: {len(rows)} pages, {sum(r['regions'] for r in rows)} regions, "
          f"{sum(r['to_ocr'] for r in rows)} to OCR. "
          f"Avg {sum(secs)/max(len(secs),1):.1f}s/page, this run {time.time()-t_all:.0f}s.")
    print(f"Check a few pages in {os.path.join(out, 'layout_previews')}")


if __name__ == "__main__":
    main()
