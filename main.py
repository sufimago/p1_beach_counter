import glob
import os

import cv2
import numpy as np

from src.background import empty_beach, foreground_mask, roi_mask, water_mask
from src.evaluation import load_annotations, match_points, mse, person_metrics
from src.people import count_blobs, detect_heads

RAW_DIR = 'data/raw'
ANNOTATIONS_DIR = 'data/annotations'
OUTPUT_DIR = 'outputs'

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

    background = empty_beach([images[name] for name in BACKGROUND_FRAMES])
    roi = roi_mask(background.shape)
    water = water_mask(background, roi)
    cv2.imwrite(f'{OUTPUT_DIR}/background.jpg', background)

    annotations = {}
    for csv_path in sorted(glob.glob(f'{ANNOTATIONS_DIR}/*.csv')):
        annotations.update(load_annotations(csv_path))
    if not annotations:
        print('No annotations found, only the detections will be saved.\n')

    results = {'baseline': [], 'heads': []}
    for name, img in images.items():
        mask = foreground_mask(img, background, roi, water)
        detections = {
            'baseline': count_blobs(mask),
            'heads': detect_heads(img, mask, water),
        }

        # Only the people inside the region of interest are evaluated (the access ramp is left out)
        gt = annotations.get(name, np.empty((0, 2)))
        gt = gt[roi[gt[:, 1].astype(int), gt[:, 0].astype(int)] > 0] if len(gt) else gt
        for method, points in detections.items():
            tp, fp, fn = match_points(gt, points, MATCH_RADIUS)
            results[method].append((name, len(gt), len(points), tp, fp, fn))

        stem = name[:-4]
        cv2.imwrite(f'{OUTPUT_DIR}/{stem}_mask.png', mask)
        overlay = draw_points(img, gt, (0, 255, 0), radius=9)        # green: annotations
        overlay = draw_points(overlay, detections['heads'], (0, 0, 255))  # red: detected heads
        cv2.imwrite(f'{OUTPUT_DIR}/{stem}_heads.jpg', overlay)

    for method, rows in results.items():
        print(f'== {method} ==')
        print(f'{"image":<16}{"real":>6}{"pred":>6}{"TP":>6}{"FP":>6}{"FN":>6}')
        for name, n_gt, n_pred, tp, fp, fn in rows:
            print(f'{name:<16}{n_gt:>6}{n_pred:>6}{tp:>6}{fp:>6}{fn:>6}')

        if annotations:
            tp, fp, fn = (sum(r[i] for r in rows) for i in (3, 4, 5))
            m = person_metrics(tp, fp, fn)
            print(f'MSE (counts): {mse([r[1] for r in rows], [r[2] for r in rows]):.1f}')
            print('precision {precision:.3f} | recall {recall:.3f} | F1 {f1:.3f} | accuracy {accuracy:.3f}'.format(**m))
        print()


if __name__ == '__main__':
    main()
