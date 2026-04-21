"""
Morphology Module for Background Removal Pipeline.

Implements morphological operations for mask refinement:
- Opening (erosion followed by dilation): removes small noise
- Closing (dilation followed by erosion): fills small holes
- Dilation: expands foreground regions
- Erosion: shrinks foreground regions

All operations use structuring elements (kernels) of configurable size and shape.
"""

import cv2
import numpy as np


def get_kernel(
    size: int = 5,
    shape: str = "ellipse",
) -> np.ndarray:
    """
    Create a morphological structuring element.

    Args:
        size: Kernel size (will be used as size x size).
        shape: Kernel shape - 'ellipse', 'rect', or 'cross'.

    Returns:
        Structuring element (numpy array).
    """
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
    Removes small bright spots (noise) from the foreground mask
    while preserving the overall shape of larger regions.

    Args:
        mask: Binary input mask.
        kernel_size: Size of the structuring element.
        kernel_shape: Shape of the structuring element.
        iterations: Number of times to apply the operation.

    Returns:
        Cleaned binary mask.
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
    Fills small holes and gaps in the foreground mask
    while preserving the overall boundary shape.

    Args:
        mask: Binary input mask.
        kernel_size: Size of the structuring element.
        kernel_shape: Shape of the structuring element.
        iterations: Number of times to apply the operation.

    Returns:
        Filled binary mask.
    """
    kernel = get_kernel(kernel_size, kernel_shape)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def dilate(
    mask: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ellipse",
    iterations: int = 1,
) -> np.ndarray:
    """
    Dilate the mask (expand foreground regions).

    Args:
        mask: Binary input mask.
        kernel_size: Size of the structuring element.
        kernel_shape: Shape of the structuring element.
        iterations: Number of dilation iterations.

    Returns:
        Dilated binary mask.
    """
    kernel = get_kernel(kernel_size, kernel_shape)
    return cv2.dilate(mask, kernel, iterations=iterations)


def erode(
    mask: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ellipse",
    iterations: int = 1,
) -> np.ndarray:
    """
    Erode the mask (shrink foreground regions).

    Args:
        mask: Binary input mask.
        kernel_size: Size of the structuring element.
        kernel_shape: Shape of the structuring element.
        iterations: Number of erosion iterations.

    Returns:
        Eroded binary mask.
    """
    kernel = get_kernel(kernel_size, kernel_shape)
    return cv2.erode(mask, kernel, iterations=iterations)


def refine_mask(
    mask: np.ndarray,
    kernel_size: int = 5,
    kernel_shape: str = "ellipse",
    opening_iterations: int = 2,
    closing_iterations: int = 2,
) -> np.ndarray:
    """
    Full morphological refinement pipeline.
    Applies opening to remove noise, then closing to fill holes.

    Args:
        mask: Binary input mask.
        kernel_size: Size of the structuring element.
        kernel_shape: Shape of the structuring element.
        opening_iterations: Number of opening iterations.
        closing_iterations: Number of closing iterations.

    Returns:
        Refined binary mask.
    """
    # Step 1: Opening removes small noise blobs
    cleaned = morphological_opening(
        mask, kernel_size, kernel_shape, opening_iterations
    )
    # Step 2: Closing fills small holes in the foreground
    filled = morphological_closing(
        cleaned, kernel_size, kernel_shape, closing_iterations
    )
    return filled
