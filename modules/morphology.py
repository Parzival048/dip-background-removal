"""
Morphology Module for Background Removal Pipeline.

Implements morphological operations for mask refinement:
- Opening (erosion followed by dilation): removes small noise
- Closing (dilation followed by erosion): fills small holes
- Dilation: expands foreground regions
- Erosion: shrinks foreground regions
- Largest contour selection: keeps only the main foreground object
- Edge feathering: smooth transitions at mask boundaries
"""

import cv2
import numpy as np


def get_kernel(
    size: int = 5,
    shape: str = "ellipse",
) -> np.ndarray:
    """Create a morphological structuring element."""
    shape_map = {
        "ellipse": cv2.MORPH_ELLIPSE,
        "rect": cv2.MORPH_RECT,
        "cross": cv2.MORPH_CROSS,
    }
    morph_shape = shape_map.get(shape, cv2.MORPH_ELLIPSE)
    return cv2.getStructuringElement(morph_shape, (size, size))


def morphological_opening(
    mask: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ellipse",
    iterations: int = 1,
) -> np.ndarray:
    """
    Apply morphological opening (erosion then dilation).
    Removes small bright spots (noise) while preserving larger regions.
    """
    kernel = get_kernel(kernel_size, kernel_shape)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)


def morphological_closing(
    mask: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ellipse",
    iterations: int = 1,
) -> np.ndarray:
    """
    Apply morphological closing (dilation then erosion).
    Fills small holes and gaps while preserving boundary shape.
    """
    kernel = get_kernel(kernel_size, kernel_shape)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def dilate(
    mask: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ellipse",
    iterations: int = 1,
) -> np.ndarray:
    """Dilate the mask (expand foreground regions)."""
    kernel = get_kernel(kernel_size, kernel_shape)
    return cv2.dilate(mask, kernel, iterations=iterations)


def erode(
    mask: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ellipse",
    iterations: int = 1,
) -> np.ndarray:
    """Erode the mask (shrink foreground regions)."""
    kernel = get_kernel(kernel_size, kernel_shape)
    return cv2.erode(mask, kernel, iterations=iterations)


def keep_largest_contour(mask: np.ndarray, top_n: int = 1) -> np.ndarray:
    """
    Keep only the largest connected region(s) in the mask.
    Eliminates scattered small foreground fragments, keeping only
    the main subject. This dramatically improves results on complex images.

    Args:
        mask: Binary input mask.
        top_n: Number of largest contours to keep.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask

    # Sort by area descending
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    result = np.zeros_like(mask)
    for i in range(min(top_n, len(contours))):
        cv2.drawContours(result, contours, i, 255, thickness=cv2.FILLED)

    return result


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """
    Fill interior holes in the foreground mask using flood fill.
    Finds a background seed point on the border, flood-fills the
    background, then inverts to detect interior holes.
    """
    h, w = mask.shape[:2]
    flood = mask.copy()

    # Find a background (0) seed point along the image border
    seed = None
    for py in range(h):
        for px in range(w):
            if (py == 0 or py == h - 1 or px == 0 or px == w - 1) and mask[py, px] == 0:
                seed = (px, py)
                break
        if seed is not None:
            break

    if seed is None:
        # All border pixels are foreground — no background to flood from
        return mask

    fill_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, fill_mask, seed, 255)
    # Invert: holes inside the original mask are now white
    flood_inv = cv2.bitwise_not(flood)
    # Combine original mask with filled holes
    return mask | flood_inv


def feather_edges(mask: np.ndarray, blur_radius: int = 3) -> np.ndarray:
    """
    Apply Gaussian blur to mask edges for smoother transitions.
    Creates a soft alpha matte at boundaries instead of harsh binary edges.
    """
    if blur_radius < 1:
        return mask
    if blur_radius % 2 == 0:
        blur_radius += 1
    return cv2.GaussianBlur(mask, (blur_radius, blur_radius), 0)


def refine_mask(
    mask: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ellipse",
    opening_iterations: int = 2,
    closing_iterations: int = 2,
) -> np.ndarray:
    """
    Full morphological refinement pipeline.
    Opening removes noise, closing fills holes.
    """
    cleaned = morphological_opening(
        mask, kernel_size, kernel_shape, opening_iterations
    )
    filled = morphological_closing(
        cleaned, kernel_size, kernel_shape, closing_iterations
    )
    return filled


def professional_refine(
    mask: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ellipse",
    opening_iterations: int = 1,
    closing_iterations: int = 2,
    keep_largest: bool = True,
    fill_interior: bool = True,
    feather: int = 3,
) -> np.ndarray:
    """
    Professional-grade mask refinement pipeline.
    Combines morphological cleanup, largest-region selection,
    hole filling, and edge feathering for clean output.
    """
    # Step 1: Morphological cleanup
    refined = refine_mask(mask, kernel_size, kernel_shape,
                          opening_iterations, closing_iterations)

    # Step 2: Keep only the largest connected component
    if keep_largest:
        refined = keep_largest_contour(refined, top_n=1)

    # Step 3: Fill interior holes
    if fill_interior:
        refined = fill_holes(refined)

    # Step 4: Final closing to smooth jagged edges
    smooth_kernel = get_kernel(max(kernel_size, 7), kernel_shape)
    refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, smooth_kernel, iterations=1)

    # Step 5: Feather edges for soft transitions
    # Preserve soft alpha values so downstream blending produces smooth edges
    if feather > 0:
        refined = feather_edges(refined, feather)

    return refined
