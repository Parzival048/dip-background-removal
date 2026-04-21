"""
Segmentation Module for Background Removal Pipeline.

Implements multiple classical segmentation techniques and combines them:
- Otsu's thresholding (global automatic threshold)
- Adaptive thresholding (local threshold adaptation)
- HSV color-based segmentation (skin/object detection via hue ranges)
- Mask combination with weighted voting
- Watershed segmentation (marker-based region growing)
"""

import cv2
import numpy as np


def otsu_threshold(blurred_gray: np.ndarray) -> np.ndarray:
    """
    Apply Otsu's automatic thresholding.
    Otsu's method finds the optimal threshold that minimizes intra-class variance,
    effectively separating foreground from background in bimodal histograms.

    Args:
        blurred_gray: Preprocessed grayscale image (ideally after Gaussian blur).

    Returns:
        Binary mask (0 or 255).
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
    Computes threshold for each pixel based on its local neighborhood,
    handling images with varying illumination across regions.

    Args:
        blurred_gray: Preprocessed grayscale image.
        block_size: Size of the local neighborhood (must be odd, >= 3).
        constant: Constant subtracted from the weighted mean.

    Returns:
        Binary mask (0 or 255).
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
    Targets common foreground colors by excluding low-saturation (grayish)
    backgrounds. Default range captures most non-background objects.

    Args:
        hsv_image: Image in HSV color space.
        lower_bound: Lower HSV bound [H, S, V]. Default: [0, 40, 40].
        upper_bound: Upper HSV bound [H, S, V]. Default: [180, 255, 255].

    Returns:
        Binary mask (0 or 255) where foreground pixels are white.
    """
    if lower_bound is None:
        lower_bound = np.array([0, 40, 40])
    if upper_bound is None:
        upper_bound = np.array([180, 255, 255])

    mask = cv2.inRange(hsv_image, lower_bound, upper_bound)
    return mask


def combine_masks(
    masks: list,
    weights: list = None,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Combine multiple binary masks using weighted voting.
    Each pixel is foreground if the weighted sum of votes exceeds the threshold.

    Args:
        masks: List of binary masks (each 0 or 255).
        weights: Weight for each mask. Default: equal weights.
        threshold: Fraction of total weight needed to classify as foreground.

    Returns:
        Combined binary mask (0 or 255).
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
        # Normalize mask to 0-1 range
        normalized = (mask.astype(np.float64) / 255.0)
        combined += normalized * weight

    # Apply threshold
    result = np.where(combined >= threshold, 255, 0).astype(np.uint8)
    return result


def watershed_segmentation(
    image: np.ndarray,
    foreground_mask: np.ndarray,
    morph_kernel_size: int = 3,
) -> np.ndarray:
    """
    Apply watershed segmentation for precise boundary detection.

    Watershed treats the image as a topographic surface and finds
    ridge lines (boundaries) between markers. We derive:
    - Sure foreground: eroded version of the mask
    - Sure background: dilated version of the mask
    - Unknown region: difference between background and foreground

    Args:
        image: Original BGR image (same size as mask).
        foreground_mask: Binary mask from combined segmentation.
        morph_kernel_size: Kernel size for morphological operations.

    Returns:
        Refined binary mask after watershed (0 or 255).
    """
    if morph_kernel_size < 1:
        morph_kernel_size = 3
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size)
    )

    # Sure background: dilate the mask to expand beyond true boundaries
    sure_bg = cv2.dilate(foreground_mask, kernel, iterations=3)

    # Sure foreground via distance transform + threshold
    dist_transform = cv2.distanceTransform(foreground_mask, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(
        dist_transform, 0.4 * dist_transform.max(), 255, cv2.THRESH_BINARY
    )
    sure_fg = sure_fg.astype(np.uint8)

    # Unknown region: background minus foreground
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Label markers for watershed
    _, markers = cv2.connectedComponents(sure_fg)
    # Increment all labels so that background is 1 (not 0)
    markers = markers + 1
    # Mark unknown regions as 0 (to be determined by watershed)
    markers[unknown == 255] = 0

    # Apply watershed algorithm
    markers = cv2.watershed(image, markers)

    # Build output mask: watershed marks boundaries as -1
    output_mask = np.zeros(foreground_mask.shape, dtype=np.uint8)
    # All regions with marker > 1 are foreground
    output_mask[markers > 1] = 255

    return output_mask, sure_fg, sure_bg


def grabcut_refinement(
    image: np.ndarray,
    mask: np.ndarray,
    iterations: int = 5,
) -> np.ndarray:
    """
    Refine segmentation mask using GrabCut algorithm.
    GrabCut uses iterative graph-cut optimization with Gaussian mixture models
    to refine the foreground/background classification.

    Args:
        image: Original BGR image.
        mask: Initial binary mask (0=background, 255=foreground).
        iterations: Number of GrabCut iterations.

    Returns:
        Refined binary mask (0 or 255).
    """
    # Convert binary mask to GrabCut format
    gc_mask = np.where(mask == 255, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)

    # Allocate models for GrabCut
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(
            image, gc_mask, None,
            bgd_model, fgd_model,
            iterations, cv2.GC_INIT_WITH_MASK
        )
    except cv2.error:
        # GrabCut can fail if the mask is all foreground or all background
        return mask

    # Extract foreground: both definite and probable foreground
    refined = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    return refined
