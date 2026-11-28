import cv2
import numpy as np


def count_blobs(mask: np.ndarray, min_area: int = 100) -> np.ndarray:
    """Baseline: every connected component of the mask is one person.

    Returns the centroids (x, y) of the components that are big enough.
    """
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[1:, cv2.CC_STAT_AREA] >= min_area  # label 0 is the background
    return centroids[1:][keep]


def hessian_eigenvalues(gray: np.ndarray, sigma: float) -> tuple:
    """Eigenvalues (l1 >= l2) of the Hessian matrix of the smoothed image."""
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    dxx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, ksize=3)

    # Eigenvalues are the solutions of x^2 - trace * x + det = 0
    trace = dxx + dyy
    det = dxx * dyy - dxy ** 2
    root = np.sqrt(np.maximum(trace ** 2 / 4 - det, 0))
    return trace / 2 + root, trace / 2 - root


def detect_heads(img: np.ndarray, mask: np.ndarray, water: np.ndarray, sigma_sand: float = 2.5,
                 sigma_water: float = 2.0, threshold: float = 8, window: int = 25,
                 max_lightness: int = 80) -> np.ndarray:
    """Finds heads as dark dots (hair) inside the foreground mask.

    Dark dot -> both eigenvalues of the Hessian are large and positive, so the score is the smallest one.
    Then non-maximum suppression (dilation) and thresholding, as in the dot detection of lesson 05.
    The window of the non-maximum suppression is about the size of a person, so we keep one dot per person.
    The swimmers are further away and only the head is visible, so the water uses a smaller sigma.
    """
    lightness = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    _, l2_sand = hessian_eigenvalues(lightness, sigma_sand)
    _, l2_water = hessian_eigenvalues(lightness, sigma_water)
    score = np.maximum(np.where(water > 0, l2_water, l2_sand), 0)

    # A pixel is a peak if it is the maximum of its neighbourhood
    local_max = cv2.dilate(score, np.ones((window, window), np.uint8))
    peaks = (score == local_max) & (score > threshold) & (mask > 0)
    # Hair is dark: drop the dots that are too bright (towel patterns, shadows under umbrellas)
    peaks &= lightness < max_lightness

    ys, xs = np.nonzero(peaks)
    return np.column_stack([xs, ys])
