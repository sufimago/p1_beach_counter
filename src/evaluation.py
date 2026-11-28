import csv
from collections import defaultdict

import numpy as np


def load_annotations(csv_path: str) -> dict:
    """Reads the makesense.ai CSV export: label, x, y, image name, width, height (no header)."""
    points = defaultdict(list)
    with open(csv_path, newline='') as f:
        for row in csv.reader(f):
            if len(row) < 4 or row[0].strip().lower() != 'person':
                continue
            points[row[3]].append((float(row[1]), float(row[2])))
    return {name: np.array(p) for name, p in points.items()}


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
