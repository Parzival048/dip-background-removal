"""
Preprocessing Module for Background Removal Pipeline.

Implements classical Digital Image Processing preprocessing steps:
- Intelligent resizing (preserves aspect ratio)
- Grayscale conversion
- HSV color space conversion
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Gaussian blur for noise reduction
- Bilateral filtering for edge-preserving smoothing
- Canny edge detection for boundary awareness
"""

import cv2
import numpy as np

# Maximum dimension for processing (keeps runtime reasonable)
MAX_DIMENSION = 1024


def resize_image(image: np.ndarray, max_dim: int = MAX_DIMENSION) -> np.ndarray:
    """
    Resize image while preserving aspect ratio.
    Only downscales if the image exceeds max_dim on either axis.
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image.copy()

    scale = max_dim / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def to_hsv(image: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to HSV color space.
    HSV separates color information (hue, saturation) from intensity (value),
    making it useful for color-based segmentation.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def apply_clahe(
    grayscale: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple = (8, 8),
) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
    Enhances local contrast while limiting noise amplification,
    improving segmentation in unevenly lit images.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(grayscale)


def apply_gaussian_blur(
    image: np.ndarray,
    kernel_size: int = 5,
) -> np.ndarray:
    """
    Apply Gaussian blur for noise reduction.
    Smooths the image to reduce high-frequency noise before thresholding.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def apply_bilateral_filter(
    image: np.ndarray,
    d: int = 9,
    sigma_color: float = 75,
    sigma_space: float = 75,
) -> np.ndarray:
    """
    Apply bilateral filter for edge-preserving smoothing.
    Reduces noise while keeping edges sharp — critical for clean segmentation
    boundaries on real-world photos.
    """
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def detect_edges(
    grayscale: np.ndarray,
    low_threshold: int = 50,
    high_threshold: int = 150,
) -> np.ndarray:
    """
    Detect edges using Canny edge detector.
    Provides boundary information that guides segmentation refinement.
    """
    return cv2.Canny(grayscale, low_threshold, high_threshold)


def preprocess(
    image: np.ndarray,
    max_dim: int = MAX_DIMENSION,
    enable_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    gaussian_kernel: int = 5,
) -> dict:
    """
    Full preprocessing pipeline. Produces multiple image representations
    for use by downstream segmentation stages.

    Returns dict with keys:
        resized, grayscale, hsv, enhanced, blurred, bilateral, edges
    """
    resized = resize_image(image, max_dim)
    grayscale = to_grayscale(resized)
    hsv = to_hsv(resized)

    if enable_clahe:
        enhanced = apply_clahe(grayscale, clip_limit=clahe_clip_limit)
    else:
        enhanced = grayscale.copy()

    blurred = apply_gaussian_blur(enhanced, kernel_size=gaussian_kernel)

    # Edge-preserving smoothing for better GrabCut input
    bilateral = apply_bilateral_filter(resized)

    # Edge map for boundary-aware refinement
    edges = detect_edges(blurred)

    return {
        "resized": resized,
        "grayscale": grayscale,
        "hsv": hsv,
        "enhanced": enhanced,
        "blurred": blurred,
        "bilateral": bilateral,
        "edges": edges,
    }
