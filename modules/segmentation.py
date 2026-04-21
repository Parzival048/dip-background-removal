"""
Segmentation Module for Background Removal Pipeline.

Implements multiple classical segmentation techniques:
- Otsu's thresholding (global automatic threshold)
- Adaptive thresholding (local threshold adaptation)
- HSV color-based segmentation
- Mask combination with weighted voting
- Watershed segmentation (marker-based region growing)
- Saliency-based foreground estimation with border prior
- GrabCut with smart initialization (rect and mask modes)
"""

import cv2
import numpy as np


def otsu_threshold(blurred_gray: np.ndarray) -> np.ndarray:
    """
    Apply Otsu's automatic thresholding.
    Finds the optimal threshold that minimizes intra-class variance.
    """
    _, mask = cv2.threshold(blurred_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def adaptive_threshold(
    blurred_gray: np.ndarray,
    block_size: int = 11,
    constant: int = 2,
) -> np.ndarray:
    """
    Apply adaptive (local) thresholding.
    Computes threshold per pixel based on local neighborhood.
    """
    if block_size % 2 == 0:
        block_size += 1
    if block_size < 3:
        block_size = 3
    return cv2.adaptiveThreshold(
        blurred_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block_size, constant
    )


def hsv_color_segmentation(
    hsv_image: np.ndarray,
    lower_bound: np.ndarray = None,
    upper_bound: np.ndarray = None,
) -> np.ndarray:
    """
    Segment foreground using HSV color space ranges.
    Targets saturated, non-gray foreground colors.
    """
    if lower_bound is None:
        lower_bound = np.array([0, 40, 40])
    if upper_bound is None:
        upper_bound = np.array([180, 255, 255])
    return cv2.inRange(hsv_image, lower_bound, upper_bound)


def combine_masks(
    masks: list,
    weights: list = None,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Combine multiple binary masks using weighted voting.
    """
    if not masks:
        raise ValueError("At least one mask is required.")

    n = len(masks)
    if weights is None:
        weights = [1.0 / n] * n
    else:
        total = sum(weights)
        weights = [w / total for w in weights]

    h, w = masks[0].shape[:2]
    combined = np.zeros((h, w), dtype=np.float64)

    for mask, weight in zip(masks, weights):
        normalized = (mask.astype(np.float64) / 255.0)
        combined += normalized * weight

    return np.where(combined >= threshold, 255, 0).astype(np.uint8)


def compute_saliency_map(image: np.ndarray) -> tuple:
    """
    Compute a saliency map using color distance from image mean + border prior.

    The border prior assumes pixels near image borders are more likely background.
    This dramatically improves foreground detection for centered subjects.

    Returns: (binary_mask, raw_saliency_map)
    """
    h, w = image.shape[:2]

    # --- Color-distance saliency in Lab space ---
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    mean_lab = lab.mean(axis=(0, 1))
    diff = lab - mean_lab
    color_saliency = np.sqrt(np.sum(diff ** 2, axis=2))

    # --- Border prior: sample colors from image borders ---
    # Compute mean color of border pixels (top, bottom, left, right strips)
    border_width = max(int(min(h, w) * 0.05), 5)
    border_pixels = np.vstack([
        lab[:border_width, :].reshape(-1, 3),       # top
        lab[-border_width:, :].reshape(-1, 3),       # bottom
        lab[:, :border_width].reshape(-1, 3),        # left
        lab[:, -border_width:].reshape(-1, 3),       # right
    ])
    border_mean = border_pixels.mean(axis=0)

    # Distance from border color (better than global mean for background estimation)
    border_diff = lab - border_mean
    border_saliency = np.sqrt(np.sum(border_diff ** 2, axis=2))

    # --- Spatial center prior: pixels closer to center are more likely foreground ---
    cy, cx = h / 2.0, w / 2.0
    y_coords, x_coords = np.mgrid[0:h, 0:w]
    dist_from_center = np.sqrt(((y_coords - cy) / cy) ** 2 + ((x_coords - cx) / cx) ** 2)
    # Invert and normalize: center = 1, corners = 0
    center_weight = 1.0 - np.clip(dist_from_center / dist_from_center.max(), 0, 1)

    # --- Combine saliencies ---
    # Weighted combination: border saliency is most important, center prior helps
    combined_saliency = (
        0.4 * (color_saliency / (color_saliency.max() + 1e-8)) +
        0.4 * (border_saliency / (border_saliency.max() + 1e-8)) +
        0.2 * center_weight
    )

    # Normalize to 0-255
    saliency_norm = ((combined_saliency - combined_saliency.min()) /
                     (combined_saliency.max() - combined_saliency.min() + 1e-8) * 255).astype(np.uint8)

    # Smooth
    saliency_norm = cv2.GaussianBlur(saliency_norm, (15, 15), 0)

    # Otsu threshold
    _, mask = cv2.threshold(saliency_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return mask, saliency_norm


def estimate_foreground_rect(image: np.ndarray, margin_ratio: float = 0.05) -> tuple:
    """
    Estimate a bounding rectangle for the foreground.
    Uses center-bias: the main subject is assumed roughly centered.
    """
    h, w = image.shape[:2]
    margin_x = max(int(w * margin_ratio), 1)
    margin_y = max(int(h * margin_ratio), 1)
    return (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)


def estimate_rect_from_mask(
    mask: np.ndarray,
    padding: int = 10,
    margin_ratio: float = 0.0,
) -> tuple:
    """
    Estimate a tight bounding rectangle from a binary mask.
    Used to create a better GrabCut init rect from saliency results.

    Args:
        mask: Binary mask where 255 = foreground.
        padding: Fixed pixel padding around the bounding box.
        margin_ratio: Additional padding as a fraction of image dimensions.
            Ensures the rect is at least margin_ratio away from all edges.
    """
    h, w = mask.shape[:2]
    coords = cv2.findNonZero(mask)
    if coords is None:
        return (1, 1, w - 2, h - 2)

    x, y, bw, bh = cv2.boundingRect(coords)

    # Combine fixed padding with ratio-based margin
    pad_x = max(padding, int(w * margin_ratio))
    pad_y = max(padding, int(h * margin_ratio))

    x = max(x - pad_x, 1)
    y = max(y - pad_y, 1)
    bw = min(bw + 2 * pad_x, w - x - 1)
    bh = min(bh + 2 * pad_y, h - y - 1)
    return (x, y, bw, bh)


def grabcut_with_rect(
    image: np.ndarray,
    rect: tuple = None,
    iterations: int = 8,
    margin_ratio: float = 0.05,
) -> np.ndarray:
    """
    Run GrabCut initialized with a bounding rectangle.
    This is the most effective classical method for foreground extraction.
    """
    h, w = image.shape[:2]
    if rect is None:
        rect = estimate_foreground_rect(image, margin_ratio)

    gc_mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(image, gc_mask, rect, bgd_model, fgd_model,
                     iterations, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        result = np.zeros((h, w), np.uint8)
        rx, ry, rw, rh = rect
        result[ry:ry+rh, rx:rx+rw] = 255
        return result

    return np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)


def grabcut_with_mask(
    image: np.ndarray,
    init_mask: np.ndarray,
    iterations: int = 5,
) -> np.ndarray:
    """
    Refine a mask using GrabCut with mask initialization.
    Creates sure-FG (eroded), sure-BG (inverse of dilated), and
    probable regions in between for iterative graph-cut optimization.
    """
    h, w = image.shape[:2]

    # Build layered GrabCut mask from binary mask
    kernel_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_lg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))

    # Sure foreground: aggressively eroded core
    eroded = cv2.erode(init_mask, kernel_sm, iterations=3)
    # Sure background: well outside the dilated mask
    dilated = cv2.dilate(init_mask, kernel_lg, iterations=3)

    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[dilated == 255] = cv2.GC_PR_FGD
    gc_mask[init_mask == 255] = cv2.GC_PR_FGD
    gc_mask[eroded == 255] = cv2.GC_FGD
    gc_mask[dilated == 0] = cv2.GC_BGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(image, gc_mask, None, bgd_model, fgd_model,
                     iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return init_mask

    return np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)


def watershed_segmentation(
    image: np.ndarray,
    foreground_mask: np.ndarray,
    morph_kernel_size: int = 3,
) -> tuple:
    """
    Apply watershed segmentation for precise boundary detection.
    Returns (refined_mask, sure_fg, sure_bg).
    """
    if morph_kernel_size < 1:
        morph_kernel_size = 3
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size)
    )

    sure_bg = cv2.dilate(foreground_mask, kernel, iterations=3)

    dist_transform = cv2.distanceTransform(foreground_mask, cv2.DIST_L2, 5)
    dist_max = dist_transform.max()
    if dist_max == 0:
        return foreground_mask, foreground_mask, sure_bg

    _, sure_fg = cv2.threshold(
        dist_transform, 0.3 * dist_max, 255, cv2.THRESH_BINARY
    )
    sure_fg = sure_fg.astype(np.uint8)

    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(image, markers)

    output_mask = np.zeros(foreground_mask.shape, dtype=np.uint8)
    output_mask[markers > 1] = 255

    return output_mask, sure_fg, sure_bg
