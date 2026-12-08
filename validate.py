"""Reproduce supplementary checks and an explicit alternating-frame grid search.

The grid below is a new reproducible audit; it does not reconstruct an unavailable
historical tuning log. No detector parameters are changed by this script.
"""
import csv
import itertools
import json

import cv2
import numpy as np

from main import ANNOTATIONS_DIR, BACKGROUND_FRAMES, MATCH_RADIUS, OUTPUT_DIR, RAW_DIR
from src.background import empty_beach, foreground_mask, roi_mask, water_mask
from src.evaluation import load_annotations, match_points, points_in_roi, summarize
from src.people import count_blobs, detect_heads, hessian_eigenvalues


def rows_for(names, gts, predictions, indices):
    return [(names[i], len(gts[i]), len(predictions[i]),
             *match_points(gts[i], predictions[i], MATCH_RADIUS)) for i in indices]


def main():
    paths = sorted(RAW_DIR.glob('*.jpg'))
    names = [p.name for p in paths]
    images = [cv2.imread(str(p)) for p in paths]
    annotations = {}
    for path in sorted(ANNOTATIONS_DIR.glob('*.csv')):
        annotations.update(load_annotations(path))
    if not names or any(n not in annotations for n in names):
        raise ValueError('Supplementary validation requires annotations for every frame.')
    if any(img is None or img.shape != (1080, 1920, 3) for img in images):
        raise ValueError('Expected readable 1920x1080 color frames.')
    background = empty_beach([images[names.index(n)] for n in BACKGROUND_FRAMES])
    roi = roi_mask(background.shape)
    water = water_mask(background, roi)
    gts = [points_in_roi(annotations[n], roi) for n in names]
    masks = [foreground_mask(img, background, roi, water) for img in images]
    baseline = [count_blobs(mask) for mask in masks]
    reference = cv2.cvtColor(images[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    camera_shifts = {}
    for name, img in zip(names, images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), response = cv2.phaseCorrelate(reference, gray)
        camera_shifts[name] = {'dx_px': dx, 'dy_px': dy, 'response': response}

    # Ablation: treat water as sand, including shadow removal and opening.
    no_water = np.zeros_like(water)
    uniform_predictions = [detect_heads(img, foreground_mask(img, background, roi, no_water), no_water)
                           for img in images]

    # Cache derivatives and maxima: parameter search need not recompute the images.
    grid = list(itertools.product((6, 8, 10), (60, 80, 100), (21, 25, 29)))
    predictions = {params: [] for params in grid}
    for img, mask in zip(images, masks):
        lightness = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
        score = np.maximum(np.where(water > 0,
                                    hessian_eigenvalues(lightness, 2.0)[1],
                                    hessian_eigenvalues(lightness, 2.5)[1]), 0)
        maxima = {w: score == cv2.dilate(score, np.ones((w, w), np.uint8))
                  for w in (21, 25, 29)}
        for threshold, max_lightness, window in grid:
            peaks = maxima[window] & (score > threshold) & (mask > 0) & (lightness < max_lightness)
            ys, xs = np.nonzero(peaks)
            predictions[(threshold, max_lightness, window)].append(np.column_stack([xs, ys]))
    all_indices = list(range(len(names)))
    folds = []
    for parity in (0, 1):
        train = all_indices[parity::2]
        test = all_indices[1 - parity::2]
        scored = [(params, summarize(rows_for(names, gts, predictions[params], train))) for params in grid]
        # Primary criterion: F1; ties: lower MSE, then deterministic grid order.
        selected, training = max(scored, key=lambda item: (item[1]['f1'], -item[1]['mse']))
        folds.append({'train_images': [names[i] for i in train],
                      'test_images': [names[i] for i in test],
                      'selected': dict(zip(('threshold', 'max_lightness', 'window'), selected)),
                      'train': training,
                      'test': summarize(rows_for(names, gts, predictions[selected], test))})

    methods = {'baseline': baseline, 'heads': predictions[(8, 80, 25)]}
    radius_results = {}
    zones = {}
    for method, preds in methods.items():
        radius_results[method] = {
            str(radius): summarize([(n, len(g), len(p), *match_points(g, p, radius))
                                    for n, g, p in zip(names, gts, preds)])
            for radius in range(5, 45, 5)}
        zones[method] = {}
        for zone, zone_mask in (('water', water), ('sand', cv2.bitwise_and(roi, cv2.bitwise_not(water)))):
            # Match within each zone independently; do not allow cross-shore pairs.
            zone_gts = [points_in_roi(g, zone_mask) for g in gts]
            zone_preds = [points_in_roi(p, zone_mask) for p in preds]
            zones[method][zone] = summarize(rows_for(names, zone_gts, zone_preds, all_indices))

    report = {'note': 'New audit grid; not a reconstruction of historical tuning. '
              'Same-day folds share a fixed background made from the first three frames; '
              'they do not measure generalization to new days or cameras.',
              'selection': 'maximize training F1, break ties with lower training MSE',
              'grid': {'threshold': [6, 8, 10], 'max_lightness': [60, 80, 100], 'window': [21, 25, 29]},
              'folds': folds, 'zones': zones, 'matching_radius_sensitivity': radius_results,
              'camera_shifts': camera_shifts,
              'without_water_branch': summarize(rows_for(names, gts, uniform_predictions, all_indices))}
    OUTPUT_DIR.mkdir(exist_ok=True)
    with open(OUTPUT_DIR / 'validation.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    with open(OUTPUT_DIR / 'grid_search.csv', 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['threshold', 'max_lightness', 'window', 'train_parity', 'f1', 'mse'])
        for params in grid:
            for parity in (0, 1):
                metrics = summarize(rows_for(names, gts, predictions[params], all_indices[parity::2]))
                writer.writerow([*params, parity, metrics['f1'], metrics['mse']])
    for fold in folds:
        print(f"Selected {fold['selected']}; held-out F1={fold['test']['f1']:.3f}")
    print('Supplementary results saved in', OUTPUT_DIR / 'validation.json')


if __name__ == '__main__':
    main()
