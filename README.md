# P1 – Beach Crowd Counting

Project 1 of **11761 – Image and Video Analysis** (Universitat de les Illes Balears, 2026-27).

Estimate the number of people on a beach from the still frames of a fixed webcam, using classical image-processing techniques, and validate the estimate against manual annotations.

**Author:** Soufyane Youbi

## Data

- `data/raw/` – 10 frames (1920×1080) of the same beach, taken hourly from 07:00 to 17:00. The file name is the UNIX timestamp.
- `data/annotations/` – manual point annotations (one point per person's head), made with [makesense.ai](https://www.makesense.ai/) and exported as a single CSV.

## Environment

```bash
conda create --name sub11761 python=3.11
conda activate sub11761
pip install -r requirements.txt
```

## Status

Work in progress.
