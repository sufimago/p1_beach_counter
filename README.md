# P1 – Beach Crowd Counting

Project 1 of **11761 – Image and Video Analysis** (Universitat de les Illes Balears, 2026-27).

Estimate the number of people on a beach from the still frames of a fixed webcam, using classical image-processing techniques, and validate the estimate against manual annotations.

**Authors:** Soufyane Youbi, Alejandro Rodríguez Arguimbau

## Method

1. **Empty beach**: pixel-wise median of the 07:00–09:00 frames.
2. **Lighting correction**: `frame = background × light`; the light is estimated with a large median filter on the ratio frame / background.
3. **Foreground mask**: color distance in CIE L\*a\*b\* > 15 inside the region of interest. On the sand, shadows are removed (darker but same color) and an opening cleans the noise. The water zone (found by hue and saturation) has no opening, so the swimmers are kept.
4. **Counting**
   - *Baseline*: connected components of the mask, one blob = one person.
   - *Heads*: dark dots with the Hessian matrix (smallest eigenvalue), non-maximum suppression with a 25×25 dilation, inside the mask and with L\* < 80.
5. **Validation**: MSE between real and predicted counts (image level) and greedy matching of points within 20 px → precision, recall, F1, accuracy (person level).

## Results (836 annotated people inside the region of interest)

| Method | Detected | MSE | Correlation | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Baseline (blobs) | 918 | 497 | 0.946 | 0.366 | 0.402 | 0.383 |
| Heads (Hessian) | 883 | 397 | 0.962 | 0.533 | 0.563 | 0.548 |

## Repository

```
data/raw/            10 frames (1920×1080), file name = UNIX timestamp
data/annotations/    makesense.ai export, one point per head
src/background.py    region of interest, water zone, empty beach, lighting, foreground mask
src/people.py        baseline (connected components) and head detector (Hessian)
src/evaluation.py    annotations, point matching, metrics
main.py              runs both methods and prints the results
make_figures.py      figures of the report
report/              4-page report (PDF and Word) and its figures
slides/              slides of the presentation (PowerPoint and PDF)
```

## How to run

```bash
conda create --name sub11761 python=3.11
conda activate sub11761
pip install -r requirements.txt

python main.py          # results per image, detections saved in outputs/
python make_figures.py  # regenerates report/figures/
python validate.py      # 27-setting audit, alternating-frame folds, zones and radius sensitivity
```

## Validation and proposal checklist

All three deliverables are included: functional source code and point annotations,
the four-page technical summary (`report/report.pdf`, editable Word version), and
presentation material (`slides/slides.pdf`, editable PowerPoint version).

`main.py` also writes `outputs/per_image.csv` and `outputs/metrics.json`.
The mean per-image accuracy requested in the proposal is **0.206** for blobs and
**0.340** for heads. Pooled accuracy is 0.237 and 0.377 respectively. Here accuracy
means TP / (TP + FP + FN), because point detection has no defined true negatives.
Missing CSV entries are treated as unlabelled images and excluded from validation;
a makesense point export cannot distinguish an unlabelled image from an explicitly
annotated empty image. Invalid or out-of-image points are excluded before ROI lookup.

`validate.py` exports `outputs/validation.json` and `outputs/grid_search.csv`.
Its explicit grid varies threshold (6, 8, 10), maximum lightness (60, 80, 100)
and suppression window (21, 25, 29). It selects training F1, breaking ties by MSE.
The two alternating-frame folds obtain held-out F1 **0.545 / 0.571**, selecting
different windows (21 / 25 px). Both folds select threshold 6, which over-counts: on
the same held-out frames the published setting (threshold 8) loses only 0.005 / 0.014 F1
but lowers the MSE from 3673 to 718 and from 483 to 75, so threshold 8 is kept.
This is a new audit, not a reconstruction of the
original tuning history; the report and slides have been corrected accordingly.
The published detector settings and main results above are unchanged.
Both folds share a morning background and one day, so these checks do not establish
generalization to new days or cameras. Zone checks match within each zone separately.

The dataset has ten frames from 07:00 to 17:00 CEST, with no 16:00 frame.
The ROI is specific to this fixed camera and 1920×1080 resolution.
The supplementary JSON also records phase-correlation shifts against the first
frame (all below 1 px in magnitude) and an ablation treating water as sand.
That ablation obtains F1 = **0.353**, compared with **0.548** for the full method;
it disables the entire water branch (both mask processing and detection scale).
The pinned requirements have been checked in a clean Python 3.11 virtual environment:
the tests pass and `metrics.json`, `per_image.csv`, `validation.json` and `grid_search.csv`
are byte-identical to those produced in the conda environment above.
All Lab thresholds use OpenCV's uint8 encoding (L ranges from 0 to 255).
Run the evaluation regression tests with `python -m unittest discover -s tests`.
