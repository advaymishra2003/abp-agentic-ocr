# Amrita Bazar Patrika: Agentic OCR (internship Parts 2 and 3)

Turns scanned pages of the *Amrita Bazar Patrika* newspaper into searchable text records,
each stamped with when and where it was printed. These records are the input for the
"chat with the past" RAG archive.

| Part | What it does | Script | Result on April 1946 (12 issues, 100 pages) |
|---|---|---|---|
| 2. Metadata | Reads date, day, page, volume, issue no., edition and Bengali date from each page header | `pipeline/extract_metadata.py` | 100/100 dates and page numbers, 12/12 issue numbers correct |
| 3. Body text | Finds every text block (IndicDLP layout) and reads it (PaddleOCR), attaching the Part 2 metadata | `pipeline/extract_layout.py`, `pipeline/extract_text.py`, `pipeline/reorder_columns.py` | 11,506 text records, ~2.9 M characters, mean line confidence 0.968, spot-check CER 1.9% |

All models are pre-trained, open-weight and used for inference only. Nothing was trained.

## Repository layout

```
pipeline/
  extract_metadata.py     Part 2: header crop -> Qwen3-VL -> consistency checks
  extract_layout.py       Part 3 step 1: IndicDLP layout detection (batch), + layout_rules.py
  layout_rules.py         cleanup rules: duplicates, wrapper boxes, furniture, scan ruler
  extract_text.py         Part 3 step 2: PaddleOCR per region, + Part 2 metadata
  reorder_columns.py      Part 3 step 3: column order inside multi-column ads
envs/                     what to install for each conda environment
results/                  outputs of the April 1946 runs (see "Outputs")
experiments/              earlier work: SAM3 header test, first hand-cropped tests, 10-page March run
jugantar_scraper/         Part 1: scraper for the Bengali daily Jugantar on NDLI, 1937-1980 (see its README)
data/                     NOT in the repo: scans go here (see "Data")
external/                 NOT in the repo: IndicDLP Live Layout Studio + weights (see setup)
```

## Data

Scans are not included (size, and they come from the National Digital Library of India).
Put them in one folder per issue:

```
data/raw/<year>/<MM_Month>/<DD>/ABP_<YYYY-MM-DD>_page<NN>.jpg
e.g. data/raw/1946/04_April/07/ABP_1946-04-07_page09.jpg
```

The date and page in the filename are used only to score results, never to make decisions.

## Setup

Three conda environments keep MLX, PyTorch and PaddlePaddle apart. Tested on an M1 MacBook Air.

**Part 2 (`abp-ocr`, Apple silicon only, because MLX needs it):**
```bash
conda create -n abp-ocr python=3.11 -y && conda activate abp-ocr
pip install -r envs/part2-metadata.txt
```

**Part 3 layout (`abp-layout`):**
```bash
mkdir -p external && cd external
git clone https://github.com/Matrix4576/IndicDLP-Live-Layout-Studio
cd IndicDLP-Live-Layout-Studio
conda create -n abp-layout python=3.11 -y && conda activate abp-layout
pip install torch torchvision && pip install -r requirements.txt
mkdir -p weights
curl -L -C - -o weights/md2_PT_indicdlp_FT.pt "https://zenodo.org/records/15881917/files/md2_PT_indicdlp_FT.pt?download=1"
curl -L -C - -o weights/doclayout_yolo_indicdlp.pt "https://zenodo.org/records/15881917/files/doclayout_yolo_indicdlp.pt?download=1"
ls -l weights/   # sizes must be 64280114 and 161475350 bytes; re-run curl if smaller
cd ../..
```

**Part 3 OCR (`abp-paddle`):**
```bash
conda create -n abp-paddle python=3.11 -y && conda activate abp-paddle
python -m pip install paddlepaddle -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
python -m pip install -r envs/part3-ocr.txt
python -c "import paddle; paddle.utils.run_check()"   # should say installed successfully
```

## Running

Run everything from the repository root. Every step resumes after an interruption: run the same
command again and finished work is skipped. Use `--force` to redo it.

```bash
# Part 2: metadata (about 25 s/page on an M1 Air)
conda activate abp-ocr
python pipeline/extract_metadata.py data/raw/1946/04_April

# Part 3, step 1: layout (about 8.5 s/page)
conda activate abp-layout
python pipeline/extract_layout.py data/raw/1946/04_April

# Part 3, step 2: OCR (about 12 min/page on a laptop CPU; use a GPU for bulk runs)
conda activate abp-paddle
python pipeline/extract_text.py results/1946-04_April_layout \
  --metadata results/1946-04_April_qwen3-vl-4b-instruct-4bit/metadata.csv

# Part 3, step 3: column order (standard library only; any Python 3)
python pipeline/reorder_columns.py results/1946-04_April_layout_text
```

**Quick test first:** layout on one issue (`data/raw/1946/04_April/01`), then
`extract_text.py ... --limit-pages 2`. On a Mac, prefix long runs with `caffeinate -is` and keep the lid open.

Useful options: `extract_metadata.py --model mlx-community/Qwen3-VL-8B-Instruct-4bit` ·
`extract_layout.py --device mps|cuda --no-boost --skip-ads` ·
`extract_text.py --issues 1946__04_April__01 --limit-pages N --det-model ... --rec-model ...`.
Each script's docstring lists every option.

## Outputs (`results/`)

| Path | Contents |
|---|---|
| `1946-04_April_qwen3-vl-4b-instruct-4bit/metadata.csv` | Part 2: one row per page with final values, raw model readings and correction flags. `summary.txt` has the accuracy |
| `1946-04_April_qwen3-vl-8b-instruct-4bit/` | Same with the 8B model (98% raw date accuracy vs 92%, but 2.6x slower) |
| `1946-04_April_layout/layout/<issue>/<page>.json` | Part 3 layout: clean regions + raw detections. `layout_summary.csv` per page |
| `1946-04_April_layout_text/text/<issue>/<page>.json` / `.txt` | Part 3 OCR: every region with its lines, scores, text and the page metadata |
| **`1946-04_April_layout_text/regions.jsonl`** | **One record per text block: text, group, box, OCR score + date, day, page, issue no., volume, edition, Bengali date. Input for the vector database** |

Example record:

```json
{"region_id": "ABP_1946-04-01_page01_r028", "file": "ABP_1946-04-01_page01.jpg",
 "date": "1946-04-01", "day": "Monday", "page": 1, "issue_no": 90, "edition": "TOWN EDITION",
 "group": "paragraph", "box": [527.4, 476.4, 754.1, 556.2], "ocr_score": 0.9911,
 "text": "The speclal train carrying Mahatma Gandhi and party left for Delhi from a wayside ..."}
```

## How it works (short)

- **Part 2:** a fixed crop of the page top (18% front page, 15% last page, 8% inside pages) is read by
  Qwen3-VL-4B. Then rules correct the model: the majority date per issue, the front page is the only page with Vol./No.,
  page numbers are checked against file order, and issue numbers follow a sequence across issues. SAM3 was tested as the
  header locator and rejected (no header boxes found).
- **Part 3:** layout uses YOLOv10x + DocLayout-YOLO (IndicDLP weights), each at 1024 and 1280 px, fused with WBF
  (same as IndicDLP Live Layout Studio). Cleanup rules remove duplicates, wrapper boxes, page furniture and the scan ruler.
  OCR uses PaddleOCR 3.7 (PP-OCRv6 medium) per region, with tall regions read in overlapping slices. Lines are ordered and
  hyphenated words rejoined, then multi-column ads are re-read column by column.

## Credits

- Layout models and fusion: IndicDLP ([Zenodo 15881917](https://zenodo.org/records/15881917)) via
  [IndicDLP Live Layout Studio](https://github.com/Matrix4576/IndicDLP-Live-Layout-Studio).
- OCR: [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR). Header reading: Qwen3-VL via [mlx-vlm](https://github.com/Blaizzy/mlx-vlm).
