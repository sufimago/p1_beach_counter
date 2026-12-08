import glob
import os
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.background import empty_beach, foreground_mask, roi_mask, water_mask
from src.evaluation import load_annotations, match_points, person_metrics, points_in_roi, summarize
from src.people import count_blobs, detect_heads

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / 'data/raw'
ANNOTATIONS_DIR = ROOT / 'data/annotations'
OUTPUT_DIR = ROOT / 'outputs'

# Frames used to build the empty beach (07:00, 08:00 and 09:00, almost nobody there)
BACKGROUND_FRAMES = ['1660366800.jpg', '1660370400.jpg', '1660374000.jpg']

MATCH_RADIUS = 20  # pixels (about half the height of a person near the shore)


def draw_points(img: np.ndarray, points: np.ndarray, color: tuple, radius: int = 6) -> np.ndarray:
    out = img.copy()
    for x, y in points:
        cv2.circle(out, (int(x), int(y)), radius, color, 2)
    return out


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    paths = sorted(glob.glob(f'{RAW_DIR}/*.jpg'))
    images = {os.path.basename(p): cv2.imread(p) for p in paths}
    if not images:
        raise ValueError(f'No JPG frames found in {RAW_DIR}')
    for name in BACKGROUND_FRAMES:
        if name not in images:
            raise ValueError(f'Missing background frame: {name}')
    for name, img in images.items():
        if img is None or img.shape != (1080, 1920, 3):
            raise ValueError(f'{name}: expected a readable 1920x1080 color frame (fixed-camera ROI).')

    background = empty_beach([images[name] for name in BACKGROUND_FRAMES])
    roi = roi_mask(background.shape)
    water = water_mask(background, roi)
    cv2.imwrite(f'{OUTPUT_DIR}/background.jpg', background)

    annotations = {}
    for csv_path in sorted(glob.glob(f'{ANNOTATIONS_DIR}/*.csv')):
        annotations.update(load_annotations(csv_path))
    if not annotations:
        print('No annotations found, only the detections will be saved.\n')
    elif set(images) - set(annotations):
        print('Images without annotations will be excluded from validation: '
              + ', '.join(sorted(set(images) - set(annotations))))

    results = {'baseline': [], 'heads': []}
    for name, img in images.items():
        mask = foreground_mask(img, background, roi, water)
        detections = {
            'baseline': count_blobs(mask),
            'heads': detect_heads(img, mask, water),
        }

        # Only the people inside the region of interest are evaluated (the access ramp is left out)
        gt = annotations.get(name, np.empty((0, 2)))
        gt = points_in_roi(gt, roi)
        for method, points in detections.items():
            if name in annotations:
                tp, fp, fn = match_points(gt, points, MATCH_RADIUS)
                results[method].append((name, len(gt), len(points), tp, fp, fn))
        if name not in annotations:
            print(f'{name}: baseline={len(detections["baseline"])}, heads={len(detections["heads"])} (unlabelled)')

        stem = name[:-4]
        cv2.imwrite(f'{OUTPUT_DIR}/{stem}_mask.png', mask)
        overlay = draw_points(img, gt, (0, 255, 0), radius=9)        # green: annotations
        overlay = draw_points(overlay, detections['heads'], (0, 0, 255))  # red: detected heads
        cv2.imwrite(f'{OUTPUT_DIR}/{stem}_heads.jpg', overlay)

    summaries = {}
    for method, rows in results.items():
        print(f'== {method} ==')
        print(f'{"image":<16}{"real":>6}{"pred":>6}{"TP":>6}{"FP":>6}{"FN":>6}')
        for name, n_gt, n_pred, tp, fp, fn in rows:
            print(f'{name:<16}{n_gt:>6}{n_pred:>6}{tp:>6}{fp:>6}{fn:>6}')

        if rows:
            m = summarize(rows)
            summaries[method] = m
            print('MSE (counts): {mse:.1f} | MAE: {mae:.1f} | correlation: {correlation}'.format(**m))
            print('precision {precision:.3f} | recall {recall:.3f} | F1 {f1:.3f} | accuracy {accuracy:.3f}'.format(**m))
            print('Mean per-image accuracy: {mean_accuracy:.3f}'.format(**m))
        print()
    with open(OUTPUT_DIR / 'metrics.json', 'w', encoding='utf-8') as f:
        json.dump({'matching_radius_px': MATCH_RADIUS, 'methods': summaries}, f, indent=2, allow_nan=False)
    with open(OUTPUT_DIR / 'per_image.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'image', 'real', 'predicted', 'tp', 'fp', 'fn', 'accuracy'])
        for method, rows in results.items():
            for row in rows:
                writer.writerow([method, *row, person_metrics(*row[3:])['accuracy']])


if __name__ == '__main__':
    main()
