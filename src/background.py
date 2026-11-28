import cv2
import numpy as np

# Sand + water area. The camera is fixed, so the polygon is drawn once by hand.
# It leaves out the sky, the mountain, the moored boats, the buildings and the awnings at the bottom.
ROI_POLYGON = np.array([
    (0, 560), (100, 450), (600, 448), (900, 445), (1250, 432), (1620, 422), (1730, 418),
    (1850, 450), (1870, 780), (1840, 1000), (1720, 1080), (560, 1080), (300, 940), (0, 860),
], dtype=np.int32)


def roi_mask(shape: tuple) -> np.ndarray:
    """Returns a binary mask (0/255) with the region of interest."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [ROI_POLYGON], 255)
    return mask


def empty_beach(images: list) -> np.ndarray:
    """Pixel-wise median of the given frames (the early morning ones, when the beach is empty).

    The median is used instead of the mean so that the few people in those frames disappear.
    """
    return np.median(np.stack(images), axis=0).astype(np.uint8)


def relight_background(img: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Adapts the background to the lighting of `img`.

    We assume img = background * light, where the light changes slowly across the image.
    A big median filter on the ratio img/background keeps the light and removes the people,
    which are small details.
    """
    img = img.astype(np.float32) + 1
    background = background.astype(np.float32) + 1
    ratio = img / background

    # Work at 1/4 of the size: faster, and the light is smooth anyway
    small = cv2.resize(ratio, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small = np.clip(small * 100, 0, 255).astype(np.uint8)  # medianBlur needs uint8 for big kernels
    small = cv2.medianBlur(small, 15).astype(np.float32) / 100
    light = cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)

    return np.clip(background * light, 0, 255).astype(np.uint8)


def to_lab(img: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Smoothed image in CIE L*a*b* (float)."""
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


def foreground_mask(img: np.ndarray, background: np.ndarray, roi: np.ndarray, threshold: float = 15) -> np.ndarray:
    """Binary mask (0/255) of what is not empty beach: people, umbrellas, towels..."""
    lab_img = to_lab(img)
    lab_bg = to_lab(relight_background(img, background))

    # Color distance in L*a*b* (perceptually uniform)
    diff = np.sqrt(np.sum((lab_img - lab_bg) ** 2, axis=2))

    # Shadows: the sand gets darker but keeps its color (a*, b* almost the same)
    lightness_ratio = (lab_img[:, :, 0] + 1) / (lab_bg[:, :, 0] + 1)
    chroma_diff = np.sqrt(np.sum((lab_img[:, :, 1:] - lab_bg[:, :, 1:]) ** 2, axis=2))
    shadow = (lightness_ratio > 0.5) & (lightness_ratio < 0.85) & (chroma_diff < 4)

    mask = ((diff > threshold) & ~shadow & (roi > 0)).astype(np.uint8) * 255
    # Opening removes the small noise (trampled sand, waves)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return mask
