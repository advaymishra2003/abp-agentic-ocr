# Reading the past: agentic OCR for *Amrita Bazar Patrika*

Turning scanned pages of a 1940s English-language Indian newspaper into **searchable text that knows when and where it was printed**,
as the input for a "chat with the past" RAG archive.

Internship at ISI / IDEAS-TIH, November 2026 · Advay Mishra

<p align="center">
  <img src="docs/images/front_page_1946-04-01.jpg" width="38%" alt="Front page of Amrita Bazar Patrika, 1 April 1946">
  &nbsp;&nbsp;
  <img src="docs/images/layout_final_1946-04-01_p1.jpg" width="38%" alt="The same page with every detected text block outlined">
  <br>
  <em>Front page, 1 April 1946: the scan (left) and every text block the pipeline finds and reads (right).</em>
</p>

---

## At a glance

| | Part | What it does | Result |
|---|---|---|---|
| 1 | **Scraper** | Downloads *Jugantar* (Bengali) page scans from NDLI, 1937–1980 | ~145 GB, every issue NDLI holds ([`jugantar_scraper/`](jugantar_scraper/)) |
| 2 | **Metadata** | Reads each page's date, day, page, volume, issue no., edition and Bengali date from its header | **100/100** dates and page numbers, **12/12** issue numbers |
| 3 | **Body text** | Finds every text block on the page and reads it, attaching the Part 2 metadata | **11,506** text blocks, **2.9 M** characters, **1.9%** character error rate (hand-checked sample) |

**Dataset:** 100 pages, 12 daily issues of *Amrita Bazar Patrika*, 1–12 April 1946, from the National Digital Library of India.
**Constraint:** open-weight models used for inference only. **Nothing was trained or fine-tuned.**
Everything runs on an M1 MacBook Air.

---

## Pipeline

```mermaid
flowchart LR
    S["Page scans<br/>one folder per issue"] --> C["Header crop<br/>by page role"]
    C --> Q["Qwen3-VL-4B<br/>reads the header"]
    Q --> R["Issue rules<br/>check and correct"]
    R --> M[("metadata.csv")]
    S --> L["IndicDLP layout<br/>2 models x 2 sizes, WBF"]
    L --> K["Cleanup rules"]
    K --> O["PaddleOCR<br/>block by block"]
    O --> F["Column fix"]
    F --> J["Join by filename"]
    M --> J
    J --> X[("regions.jsonl")]
```

The design follows the agent architecture set out for the project: each component is a function with one job
(locate the header, parse the header, detect the layout, read the text), and a verification step checks their outputs
against each other. In this version the components run in a fixed order. An LLM orchestrator that calls them as tools
and decides when to look again is the natural next step (see [Limitations and next steps](#limitations-and-next-steps)).

---

## Part 2: Metadata

### The problem

A block of text in the archive is only useful if we know when and where it was printed, so every page needs its
**date, page number and issue number**. The archive cannot supply them: NDLI numbers *Amrita Bazar Patrika* pages in one
long sequence (`abp/37523` is page 1 of the 30 January 1948 Extra Ordinary Issue reporting Gandhi's assassination, but the
number says nothing about that). The metadata has to be read off the page.

<p align="center">
  <img src="docs/images/header_crop_front.jpg" width="80%" alt="Front-page header of 1 April 1946">
  <br><em>Front-page header, 1 April 1946: date, Vol. LXXVIII No. 90, Town Edition and the Bengali date under the masthead.</em>
</p>

Seven fields are read: date, weekday, page, volume, issue number, edition and Bengali date.

### The challenges

| Finding the header | Headers differ by page | Small, worn type |
|---|---|---|
| <img src="docs/images/sam3_header_test.jpg" width="260" alt="SAM3 overlay boxing 1946-47 in a headline"> | <img src="docs/images/header_crop_inside.jpg" width="320" alt="Thin inside-page header"> | <img src="docs/images/qwen_misread_1916.jpg" width="320" alt="Faint printed date"> |
| SAM3 (text-prompted segmentation) found no header with four prompts; asked for "date", it boxed "1946-47" inside a headline. | The front page has a full masthead; inside pages have one thin running line. | Qwen read this date as 1916-04-05. Seven of its eight date errors were one wrong digit in the year, all on inside pages. |

### The approach

1. **Crop the header by page role.** No detector: a fixed strip from the top, sized by the page's position in its issue folder.

   | Front page: top 18% | Back page: top 15% | Inside page: top 8% |
   |---|---|---|
   | <img src="docs/images/header_crop_front.jpg" width="280"> | <img src="docs/images/header_crop_back.jpg" width="280"> | <img src="docs/images/header_crop_inside.jpg" width="280"> |

2. **Qwen3-VL-4B reads each crop** (4-bit, local, via MLX) and answers in JSON:
   ```json
   {"date": "1946-04-01", "day": "MONDAY", "volume": "LXXVIII", "issue_no": 90, "edition": "TOWN EDITION",
    "bengali_date": "CHAITRA 18, 1352 B.S."}
   ```
   Reading a small strip instead of the whole page keeps it fast (about 25 s per page on the laptop).

3. **Fixed rules check every page against the rest of its issue**, and every correction is flagged in the output:
   - the issue's **majority date** wins;
   - a **page number** must match the page's position in the folder (missing ones are filled from it);
   - only the front page prints **Vol./No.**, so its volume, issue number and edition apply to every page;
   - **issue numbers rise by one per published day**.

### Results

Scored against the dates and page numbers in the scraper's filenames (`ABP_1946-04-05_page02.jpg`), which are used **only for scoring**, never as input.

| | Qwen alone | After the rules |
|---|---|---|
| Dates | 91 / 99 returned (91.9%) | **100 / 100** |
| Page numbers | 75 / 75 returned (100%) | **100 / 100** ¹ |
| Issue numbers | 10 / 12 | **12 / 12** ² |

¹ The 25 pages with no number read (mostly front and back pages, which print none) are filled from page order, which matches the labels by construction.
² Filenames carry no issue numbers, so this is a consistency check: the corrected numbers form an unbroken daily run.

| 1 Apr | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 90 | 91 | 92 | 93 | 94 | 95 | 96 | 97 | **98** (read 95) | **99** (read 93) | 100 | 101 |

**Model size:** Qwen3-VL-**8B** reads dates slightly better (97/99) but takes **110 min** for the 100 pages against **42 min** for the 4B model, so the 4B model is used for bulk runs.

### Limitations

<p align="center">
  <img src="docs/images/sunday_magazine_crop_line.jpg" width="85%" alt="Sunday magazine page with the date printed below the crop line">
  <br><em>Sunday magazine, 7 April, page 9: the date is printed below the 8% crop line (red), so Qwen saw none; the rules filled it from the issue.</em>
</p>

- The rules assume scans are already sorted **one folder per issue, in page order**.
- Some 100% figures are **consistency checks, not label comparisons** (see the footnotes above).
- The **Bengali date** is read on every front page but not yet scored.

---

## Part 3: Body text

### The problem

A newspaper page is not one text but **dozens of separate blocks** (about 120 per page here): headlines, columns, ads,
tables and datelines side by side. Reading the page as one image mixes columns and stories together. The archive needs
each block separately, in order, with its page's date and issue.

<p align="center">
  <img src="docs/images/classifieds_page_1946-04-07_p2.jpg" width="35%" alt="Dense page of classified ads">
  <br><em>7 April 1946, page 2: classified advertisements.</em>
</p>

### The challenges

| Duplicate boxes | News labelled as ads |
|---|---|
| <img src="docs/images/layout_before_cleanup.jpg" width="520" alt="Headlines covered by two or three stacked boxes with different labels"> | <img src="docs/images/news_labelled_as_ad.jpg" width="300" alt="Lord Gort Dead"> |
| Layout uses two IndicDLP models at two image sizes, fused with **Weighted Boxes Fusion (WBF)**. WBF only merges boxes with the **same label**, so when the models disagree (headline vs section-title), the same headline survives two or three times. On screen they overlap exactly and look like one box. | "Lord Gort Dead" is a Reuters report the detector labelled **advertisement**, so simply discarding ads would lose real news. |

Tall regions, such as a full column of classified ads, also lose their small print if read in one pass.

### The approach

<p align="center">
  <img src="docs/images/layout_after_cleanup.jpg" width="70%" alt="The same headlines after cleanup, one box each">
  <br><em>The same area after cleanup: one box per block (red headline, orange subtitle, blue paragraph).</em>
</p>

1. **Layout:** the two IndicDLP models (YOLOv10x and DocLayout-YOLO), each at 1024 and 1280 px, fused with WBF:
   the configuration of the [IndicDLP Live Layout Studio](https://github.com/Matrix4576/IndicDLP-Live-Layout-Studio), run as a batch script.
2. **Cleanup** (`layout_rules.py`), which the app does not do:
   - near-identical boxes (IoU ≥ 0.80) → keep the most confident, record the other labels;
   - a box 85% inside another → drop the less confident of the two;
   - page furniture (masthead, running header, page number) and the scanner's ruler strip → removed;
   - IndicDLP's 42 labels → grouped into headline, subtitle, paragraph, caption, advertisement, table, dateline, jumpline.
3. **OCR** (`extract_text.py`): each block is cropped and read with **PaddleOCR (PP-OCRv6 medium)**; tall blocks are read in
   900 px slices overlapping by 120 px. Overlap duplicates are removed, lines ordered and hyphenated words rejoined.
   Ads are read and tagged, not discarded.
4. **Column fix** (`reorder_columns.py`): two-column ads are read down each column (27 regions).
5. **Join:** the Part 2 metadata is attached to every block by filename → `regions.jsonl`.

### Results

| One block: scan | One block: OCR text |
|---|---|
| <img src="docs/images/ocr_example_paragraph.jpg" width="380" alt="Scanned paragraph about the Azad-Rutherford talks"> | During the Azad-Rutherford talks **Jasting** over two and half hours yesterday much of the discussion centred round Bihar's food, cloth and pestilence questions. The public opinion therefore will be shortly marshalled against the prevailing social crimes such as hoarding and profiteering on people's consumable **sommodities**<br><br>*Two wrong letters in about 300 ("lasting", and "commodities" where the paper is torn).* |

| Measure | Value |
|---|---|
| Layout boxes after fusion → regions after cleanup | 16,283 → 11,973 (2,361 duplicates removed) |
| Text blocks with text | **11,506** (123,141 lines, 2,905,424 characters) |
| Character error rate, 4 hand-transcribed regions | **1.9%** (24 errors in 1,240 characters) |
| Mean PaddleOCR line confidence (model's own score) | 0.968 (headlines 0.993, paragraphs 0.972, datelines 0.872) |
| Speed on the laptop CPU | layout 8.5 s/page, OCR about 12 min/page (19.8 h for 100 pages) |

### Limitations

| | |
|---|---|
| <img src="docs/images/ocr_example_tea_ad.jpg" width="260" alt="Tea merchant advertisement"> | **Ads are the weak spot.** This ad scored 0.94 confidence yet reads `TELEGRAM: HOLSELTI TEA THE B.K.SAHAEBROS.Ln. … DALCOTTA`: confidence is not accuracy. |

- **Layout is not measured:** there are no hand-drawn reference boxes; it was checked by eye.
- **Small accuracy sample:** the 1.9% comes from four hand-picked regions.
- **Blocks, not articles:** stories are not yet joined across columns or pages (29 "continued" notes were found).
- **Slow on CPU:** a GPU is needed for bulk runs.

---

## Output

`results/1946-04_April_layout_text/regions.jsonl` has **one record per text block**: its text, type, position and confidence,
plus the date, page and issue of its page. This is the input for the retrieval archive.

```json
{"region_id": "ABP_1946-04-01_page01_r038", "file": "ABP_1946-04-01_page01.jpg",
 "date": "1946-04-01", "day": "Monday", "page": 1, "issue_no": 90, "volume": "LXXVIII",
 "edition": "TOWN EDITION", "bengali_date": "CHAITRA 18, 1352 B.S.", "is_sunday_edition": false,
 "group": "paragraph", "source_label": "paragraph", "layout_conf": 0.9454,
 "box": [758.2, 605.4, 984.3, 709.7], "ocr_score": 0.9857, "n_lines": 9, "column_ordered": false,
 "text": "During the Azad-Rutherford talks Jasting over two and half hours yesterday ..."}
```

| Path | Contents |
|---|---|
| `1946-04_April_qwen3-vl-4b-instruct-4bit/metadata.csv` | Part 2: one row per page with final values, raw model readings and correction flags. `summary.txt` has the accuracy |
| `1946-04_April_qwen3-vl-8b-instruct-4bit/` | The same with the 8B model |
| `1946-04_April_layout/layout/<issue>/<page>.json` | Part 3 layout: clean regions (with `alt_labels`) and raw detections; `layout_summary.csv` per page |
| `1946-04_April_layout_text/text/<issue>/<page>.json` / `.txt` | Part 3 OCR: every region with its lines, scores and text; `.txt` is the page in reading order |
| **`1946-04_April_layout_text/regions.jsonl`** | **The final file: one record per text block with its metadata** |

---

## Repository layout

```
pipeline/
  extract_metadata.py     Part 2: header crop -> Qwen3-VL -> consistency checks
  extract_layout.py       Part 3 step 1: IndicDLP layout detection (batch), + layout_rules.py
  layout_rules.py         cleanup rules: duplicates, wrapper boxes, furniture, scan ruler
  extract_text.py         Part 3 step 2: PaddleOCR per region, + Part 2 metadata
  reorder_columns.py      Part 3 step 3: column order inside multi-column ads
jugantar_scraper/         Part 1: scraper for the Bengali daily Jugantar on NDLI, 1937-1980 (see its README)
envs/                     what to install for each conda environment
results/                  outputs of the April 1946 runs (see "Output")
experiments/              earlier work: SAM3 header test, first hand-cropped tests, 10-page March run
docs/images/              figures used in this README
data/                     NOT in the repo: scans go here (see "Data")
external/                 NOT in the repo: IndicDLP Live Layout Studio + weights (see "Setup")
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

---

## Limitations and next steps

- **Measure properly:** hand-label 5–10 pages for a real layout score (precision, recall, mAP) and a larger OCR error-rate sample.
- **Close the loop:** an LLM orchestrator that calls these components as tools and re-checks when a test fails
  (for example, re-cropping deeper when no date is found, or re-reading with the 8B model when a page disagrees with its issue).
- **Score the Bengali date** by converting the known English dates.
- **Part 4, linking:** join blocks into articles across columns and pages, using block positions and the "continued" notes.
- **Speed:** run Qwen and PaddleOCR on a GPU (e.g. Kaggle) for bulk runs.
- **Retrieval:** load `regions.jsonl` into the vector database for the RAG archive.

## Credits

- Supervision and project design: Sujoy K. Biswas (ISI / IDEAS-TIH).
- Layout models: IndicDLP ([Zenodo 15881917](https://zenodo.org/records/15881917)), run in the multi-scale fusion setup of the
  [IndicDLP Live Layout Studio](https://github.com/Matrix4576/IndicDLP-Live-Layout-Studio).
- OCR: [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR). Header reading: Qwen3-VL via [mlx-vlm](https://github.com/Blaizzy/mlx-vlm).
- Amrita Bazar Patrika April 1946 scans collected from the National Digital Library of India by Gaurav Vyas (https://drive.google.com/drive/folders/1ZGsZ6q43gG9DgHyAxHSi8deW60N01IoV).
