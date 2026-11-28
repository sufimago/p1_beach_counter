"""Generates the figures of the report (report/figures)."""
import glob
import os
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
from matplotlib import pyplot as plt

from main import BACKGROUND_FRAMES, MATCH_RADIUS
from src.background import empty_beach, foreground_mask, relight_background, roi_mask, to_lab, water_mask
from src.evaluation import greedy_match, load_annotations, match_points, person_metrics
from src.people import count_blobs, detect_heads, hessian_eigenvalues

FIG_DIR = 'report/figures'

# Colors
INK = '#0b0b0b'
INK_2 = '#52514e'
GRID = '#e5e4df'
SURFACE = '#fcfcfb'
BLUE = '#2a78d6'    # heads method
ORANGE = '#eb6834'  # baseline

plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': INK_2, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK_2, 'ytick.color': INK_2, 'axes.facecolor': SURFACE, 'figure.facecolor': 'white',
    'axes.spines.top': False, 'axes.spines.right': False,
})


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def hour(name):
    t = datetime.fromtimestamp(int(name[:-4]), tz=timezone.utc) + timedelta(hours=2)  # local time (CEST)
    return t.strftime('%H:%M')


def show_images(panels, titles, path, ncols, crop=None, size=(12, 6)):
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=size)
    for ax, img, title in zip(np.ravel(axs), panels, titles):
        if crop is not None:
            img = img[crop[0]:crop[1], crop[2]:crop[3]]
        ax.imshow(img, cmap='gray' if img.ndim == 2 else None)
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    for ax in np.ravel(axs)[len(panels):]:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    paths = sorted(glob.glob('data/raw/*.jpg'))
    names = [os.path.basename(p) for p in paths]
    images = [cv2.imread(p) for p in paths]

    background = empty_beach([images[names.index(n)] for n in BACKGROUND_FRAMES])
    roi = roi_mask(background.shape)
    water = water_mask(background, roi)
    annotations = {}
    for csv_path in sorted(glob.glob('data/annotations/*.csv')):
        annotations.update(load_annotations(csv_path))
    gts = []
    for n in names:
        gt = annotations.get(n, np.empty((0, 2)))
        gts.append(gt[roi[gt[:, 1].astype(int), gt[:, 0].astype(int)] > 0] if len(gt) else gt)

    masks = [foreground_mask(img, background, roi, water) for img in images]
    preds = {'Baseline (blobs)': [count_blobs(m) for m in masks],
             'Heads (Hessian)': [detect_heads(img, m, water) for img, m in zip(images, masks)]}
    colors = {'Baseline (blobs)': ORANGE, 'Heads (Hessian)': BLUE}

    # 1. Region of interest and the two possible backgrounds
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_view = images[names.index('1660392000.jpg')].copy()
    cv2.drawContours(roi_view, contours, -1, (0, 0, 255), 4)
    contours, _ = cv2.findContours(water, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(roi_view, contours, -1, (255, 160, 0), 4)
    all_median = empty_beach(images)
    show_images([rgb(roi_view), rgb(all_median), rgb(background)],
                ['ROI (red) and water zone (blue)', 'Median of the 10 frames', 'Median of 07:00-09:00 (used)'],
                f'{FIG_DIR}/background.png', ncols=3, size=(13, 2.8))

    # 2. Why the illumination correction and the shadow test are needed (10:00, strong sun)
    idx = names.index('1660377600.jpg')
    img = images[idx]
    diff_raw = np.sqrt(np.sum((to_lab(img) - to_lab(background)) ** 2, axis=2))
    mask_raw = ((diff_raw > 15) & (roi > 0)).astype(np.uint8) * 255
    show_images([rgb(img), mask_raw, masks[idx]],
                ['10:00 frame', 'Difference without correction', 'With illumination + shadow correction'],
                f'{FIG_DIR}/illumination.png', ncols=3, crop=(400, 1080, 0, 1920), size=(13, 2.6))

    # 3. Pipeline step by step on a crowded frame (14:00)
    idx = names.index('1660392000.jpg')
    img = images[idx]
    relit = relight_background(img, background)
    diff = np.sqrt(np.sum((to_lab(img) - to_lab(relit)) ** 2, axis=2))
    lightness = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    score = np.maximum(hessian_eigenvalues(lightness, 2.5)[1], 0)
    det = img.copy()
    for x, y in preds['Heads (Hessian)'][idx]:
        cv2.circle(det, (int(x), int(y)), 7, (0, 0, 255), 2)
    show_images([rgb(img), rgb(relit), np.clip(diff * 4, 0, 255).astype(np.uint8), masks[idx],
                 np.clip(score * 20, 0, 255).astype(np.uint8), rgb(det)],
                ['1. Frame (14:00)', '2. Empty beach, relit', '3. Color distance (L*a*b*)', '4. Foreground mask',
                 '5. Hessian dark-dot score', '6. Detected heads'],
                f'{FIG_DIR}/pipeline.png', ncols=3, crop=(440, 700, 380, 1100), size=(12, 4.4))

    # 4. Real vs predicted count per frame
    hours = [hour(n) for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    real = [len(g) for g in gts]
    ax.plot(x, real, color=INK_2, linewidth=1.5, marker='o', markersize=6, label='Annotated')
    for method, p in preds.items():
        ax.plot(x, [len(q) for q in p], color=colors[method], linewidth=1.5, marker='o', markersize=6, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(hours)
    ax.set_xlabel('Time of the frame')
    ax.set_ylabel('Number of people')
    ax.legend(frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(f'{FIG_DIR}/counts.png', dpi=150)
    plt.close(fig)

    # 5. F1 depending on the matching radius
    radii = np.arange(5, 45, 5)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for method, p in preds.items():
        f1 = []
        for r in radii:
            t = [match_points(g, q, r) for g, q in zip(gts, p)]
            f1.append(person_metrics(*[sum(v[i] for v in t) for i in range(3)])['f1'])
        ax.plot(radii, f1, color=colors[method], linewidth=1.5, marker='o', markersize=6, label=method)
    ax.axvline(MATCH_RADIUS, color=INK_2, linestyle=':', linewidth=1)
    ax.text(MATCH_RADIUS + 0.6, 0.05, 'radius used', color=INK_2, fontsize=9)
    ax.set_ylim(0, 0.7)
    ax.set_xlabel('Matching radius (px)')
    ax.set_ylabel('F1 (person level)')
    ax.legend(frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(f'{FIG_DIR}/radius.png', dpi=150)
    plt.close(fig)

    # 6. Hits and errors of the heads method on a crop (13:00)
    idx = names.index('1660388400.jpg')
    gt, pred = gts[idx], preds['Heads (Hessian)'][idx]
    matches = greedy_match(gt, pred, MATCH_RADIUS)
    hit_gt = {i for i, _ in matches}
    hit_pred = {j for _, j in matches}
    view = images[idx].copy()
    for j, (px, py) in enumerate(pred):
        if j in hit_pred:
            cv2.circle(view, (int(px), int(py)), 7, (0, 200, 0), 2)                  # TP: green circle
        else:
            cv2.drawMarker(view, (int(px), int(py)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)  # FP: red cross
    for i, (gx, gy) in enumerate(gt):
        if i not in hit_gt:
            cv2.drawMarker(view, (int(gx), int(gy)), (255, 200, 0), cv2.MARKER_TRIANGLE_UP, 12, 2)  # FN: cyan triangle
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(rgb(view[440:700, 700:1500]))
    ax.axis('off')
    ax.set_title('13:00 - green circle: correct head, red cross: false detection, cyan triangle: missed person',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f'{FIG_DIR}/errors.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    print('Figures saved in', FIG_DIR)


if __name__ == '__main__':
    main()
