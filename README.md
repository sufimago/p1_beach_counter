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
```
