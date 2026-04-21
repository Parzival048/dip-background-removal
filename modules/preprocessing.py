"""
Preprocessing Module for Background Removal Pipeline.

Implements classical Digital Image Processing preprocessing steps:
- Intelligent resizing (preserves aspect ratio)
- Grayscale conversion
- HSV color space conversion
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Gaussian blur for noise reduction
"""

import cv2
import numpy as np

# Maximum dimension for processing (keeps runtime reasonable)
MAX_DIMENSION = 1024


def resize_image(image: np.ndarray, max_dim: int = MAX_DIMENSION) -> np.ndarray:
    """
    Resize image while preserving aspect ratio.
    Only downscales if the image exceeds max_dim on either axis.

    Args:
        image: Input BGR image.
        max_dim: Maximum allowed dimension (width or height).

    Returns:
        Resized BGR image.
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image.copy()

    scale = max_dim / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to grayscale.

    Args:
        image: Input BGR image.

    Returns:
        Single-channel grayscale image.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def to_hsv(image: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to HSV color space.
    HSV separates color information (hue, saturation) from intensity (value),
    making it useful for color-based segmentation.

    Args:
        image: Input BGR image.

    Returns:
        HSV image.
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

    Args:
        grayscale: Single-channel grayscale image.
        clip_limit: Threshold for contrast limiting.
        tile_grid_size: Size of the grid for histogram equalization.

    Returns:
        Contrast-enhanced grayscale image.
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

    Args:
        image: Input image (grayscale or color).
        kernel_size: Size of the Gaussian kernel (must be odd).

    Returns:
        Blurred image.
    """
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def preprocess(
    image: np.ndarray,
    max_dim: int = MAX_DIMENSION,
    enable_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    gaussian_kernel: int = 5,
) -> dict:
    """
    Full preprocessing pipeline.

    Args:
        image: Input BGR image.
        max_dim: Maximum dimension for resizing.
        enable_clahe: Whether to apply CLAHE enhancement.
        clahe_clip_limit: CLAHE clip limit parameter.
        gaussian_kernel: Gaussian blur kernel size.

    Returns:
        Dictionary containing all preprocessed representations:
        - 'resized': Resized BGR image
        - 'grayscale': Grayscale image
        - 'hsv': HSV color space image
        - 'enhanced': CLAHE-enhanced grayscale (or plain grayscale if CLAHE disabled)
        - 'blurred': Gaussian-blurred enhanced image
    """
    resized = resize_image(image, max_dim)
    grayscale = to_grayscale(resized)
    hsv = to_hsv(resized)

    if enable_clahe:
        enhanced = apply_clahe(grayscale, clip_limit=clahe_clip_limit)
    else:
        enhanced = grayscale.copy()

    blurred = apply_gaussian_blur(enhanced, kernel_size=gaussian_kernel)

    return {
        "resized": resized,
        "grayscale": grayscale,
        "hsv": hsv,
        "enhanced": enhanced,
        "blurred": blurred,
    }
