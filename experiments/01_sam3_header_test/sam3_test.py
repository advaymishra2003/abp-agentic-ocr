"""
Step 3 - SAM3 header-finding test (A1).

Runs several text prompts on full newspaper scans and saves an overlay
image per scan so you can see which prompt finds the header best.

Usage (from ~/abp-agentic-ocr with `conda activate abp-ocr`):
    python scripts/sam3_test.py scans/page1.jpg scans/page4.jpg

If you get an MPS error, run on CPU instead:
    DEVICE=cpu python scripts/sam3_test.py scans/page1.jpg
"""
import os
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from PIL import Image, ImageDraw
from transformers import Sam3Model, Sam3Processor

# Candidate prompts - SAM3 works best with short noun phrases.
PROMPTS = [
    "newspaper masthead",
    "newspaper header",
    "page header",
    "newspaper title",
    "date",
]
COLORS = ["red", "blue", "green", "orange", "purple"]
THRESHOLD = 0.4  # lower = more (and noisier) detections

device = os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device}")

print("Loading SAM3 (first run downloads the weights)...")
model = Sam3Model.from_pretrained("facebook/sam3").to(device).eval()
processor = Sam3Processor.from_pretrained("facebook/sam3")

os.makedirs("outputs", exist_ok=True)

for path in sys.argv[1:]:
    image = Image.open(path).convert("RGB")
    W, H = image.size
    print(f"\n=== {path}  ({W}x{H}) ===")

    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    line_w = max(4, W // 300)

    for prompt, color in zip(PROMPTS, COLORS):
        t0 = time.time()
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=THRESHOLD,
            mask_threshold=0.5,
            target_sizes=inputs.get("original_sizes").tolist(),
        )[0]
        dt = time.time() - t0

        boxes = results["boxes"].cpu().tolist()
        scores = results["scores"].cpu().tolist()
        print(f'  [{color:6}] "{prompt}": {len(boxes)} box(es) in {dt:.1f}s')
        for (x0, y0, x1, y1), s in sorted(zip(boxes, scores), key=lambda b: -b[1]):
            # y-range as % of page height: a header should sit near the top (~0-15%)
            print(f"           score={s:.2f}  box=({x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f})"
                  f"  y={100*y0/H:.0f}%-{100*y1/H:.0f}%  width={100*(x1-x0)/W:.0f}%")
            draw.rectangle([x0, y0, x1, y1], outline=color, width=line_w)

    # Save a smaller overlay so it's easy to view/share
    overlay.thumbnail((1600, 1600))
    out = os.path.join("outputs", os.path.splitext(os.path.basename(path))[0] + "_sam3.jpg")
    overlay.save(out, quality=90)
    print(f"  -> saved {out}")
