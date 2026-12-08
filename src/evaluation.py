import csv
from collections import defaultdict

import numpy as np


def load_annotations(csv_path: str) -> dict:
    """Reads the makesense.ai CSV export: label, x, y, image name, width, height (no header)."""
    points = defaultdict(list)
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        for row in csv.reader(f):
            if len(row) < 4 or row[0].strip().lower() != 'person':
                continue
            points[row[3]].append((float(row[1]), float(row[2])))
    return {name: np.array(p) for name, p in points.items()}


def points_in_roi(points: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """Keep finite points inside the image and ROI before indexing the mask."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    h, w = roi.shape
    valid = np.isfinite(points).all(axis=1)
    valid &= (points[:, 0] >= 0) & (points[:, 0] < w)
    valid &= (points[:, 1] >= 0) & (points[:, 1] < h)
    points = points[valid]
    return points[roi[points[:, 1].astype(int), points[:, 0].astype(int)] > 0]


def count_metrics(true_counts: list, predicted_counts: list) -> dict:
    """Count errors and Pearson r (undefined for constant counts)."""
    true = np.asarray(true_counts, dtype=float)
    pred = np.asarray(predicted_counts, dtype=float)
    if true.shape != pred.shape or true.ndim != 1 or not true.size:
        raise ValueError('Counts must be nonempty one-dimensional arrays of the same size.')
    correlation = float(np.corrcoef(true, pred)[0, 1]) if np.std(true) and np.std(pred) else None
    return {'mse': mse(true, pred), 'mae': float(np.mean(np.abs(true - pred))),
            'correlation': correlation}


def summarize(rows: list) -> dict:
    """Aggregate (name, real, pred, TP, FP, FN) rows; average accuracy per frame."""
    if not rows:
        return {}
    totals = [sum(row[i] for row in rows) for i in (3, 4, 5)]
    return {**count_metrics([r[1] for r in rows], [r[2] for r in rows]),
            **person_metrics(*totals),
            'mean_accuracy': float(np.mean([person_metrics(*r[3:])['accuracy'] for r in rows])),
            'images': len(rows), 'annotated': sum(r[1] for r in rows),
            'detected': sum(r[2] for r in rows),
            'tp': totals[0], 'fp': totals[1], 'fn': totals[2]}


def greedy_match(gt: np.ndarray, pred: np.ndarray, radius: float) -> list:
    """Greedy matching: the closest pairs (gt, pred) are matched first, each point only once.

    Returns the list of matched index pairs (i_gt, j_pred).
    """
    if len(gt) == 0 or len(pred) == 0:
        return []

    dist = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    pairs = np.argwhere(dist <= radius)
    pairs = pairs[np.argsort(dist[pairs[:, 0], pairs[:, 1]])]

    used_gt, used_pred, matches = set(), set(), []
    for i, j in pairs:
        if i not in used_gt and j not in used_pred:
            used_gt.add(i)
            used_pred.add(j)
            matches.append((i, j))
    return matches


def match_points(gt: np.ndarray, pred: np.ndarray, radius: float) -> tuple:
    """Returns (TP, FP, FN) after matching the detections with the annotations."""
    tp = len(greedy_match(gt, pred, radius))
    return tp, len(pred) - tp, len(gt) - tp


def person_metrics(tp: int, fp: int, fn: int) -> dict:
    """Precision, recall, F1 and accuracy = TP / (TP + FP + FN) (there are no true negatives)."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    return {'precision': precision, 'recall': recall, 'f1': f1, 'accuracy': accuracy}


def mse(true_counts: list, predicted_counts: list) -> float:
    """Image-level error: mean squared error between the real and the predicted number of people."""
    true_counts = np.array(true_counts, dtype=float)
    predicted_counts = np.array(predicted_counts, dtype=float)
    return float(np.mean((true_counts - predicted_counts) ** 2))
