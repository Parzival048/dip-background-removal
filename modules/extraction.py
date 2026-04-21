"""
Extraction Module for Background Removal Pipeline.

Applies the final segmentation mask to produce output images:
- Transparent background (BGRA PNG)
- Solid color background replacement
- Custom image background replacement

Also provides mask overlay visualization for debugging.
"""

import cv2
import numpy as np


def apply_mask_transparent(
    image: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Remove background by applying mask as alpha channel.
    Produces a 4-channel BGRA image where background pixels are fully transparent.

    Args:
        image: Original BGR image.
        mask: Binary mask (0=background, 255=foreground).

    Returns:
        BGRA image with transparent background.
    """
    # Convert BGR to BGRA
    bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    # Set alpha channel from mask
    bgra[:, :, 3] = mask
    return bgra


def apply_mask_solid_color(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple = (255, 255, 255),
) -> np.ndarray:
    """
    Replace background with a solid color.

    Args:
        image: Original BGR image.
        mask: Binary mask (0=background, 255=foreground).
        color: BGR tuple for background color. Default: white.

    Returns:
        BGR image with solid color background.
    """
    # Create solid color background
    background = np.full_like(image, color, dtype=np.uint8)

    # Normalize mask to 0-1 for blending
    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0

    # Blend: foreground from original, background from solid color
    result = (image.astype(np.float32) * mask_3ch +
              background.astype(np.float32) * (1.0 - mask_3ch))
    return result.astype(np.uint8)


def apply_mask_custom_background(
    image: np.ndarray,
    mask: np.ndarray,
    background_image: np.ndarray,
) -> np.ndarray:
    """
    Replace background with a custom image.

    Args:
        image: Original BGR image.
        mask: Binary mask (0=background, 255=foreground).
        background_image: BGR image to use as background.

    Returns:
        BGR image with custom background.
    """
    # Resize background to match foreground dimensions
    h, w = image.shape[:2]
    bg_resized = cv2.resize(background_image, (w, h), interpolation=cv2.INTER_AREA)

    # Normalize mask to 0-1 for blending
    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0

    # Blend foreground and background
    result = (image.astype(np.float32) * mask_3ch +
              bg_resized.astype(np.float32) * (1.0 - mask_3ch))
    return result.astype(np.uint8)


def create_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple = (0, 255, 0),
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Create a visualization showing the mask overlaid on the original image.
    Useful for debugging and understanding segmentation quality.

    Args:
        image: Original BGR image.
        mask: Binary mask (0=background, 255=foreground).
        color: BGR color for the overlay. Default: green.
        alpha: Overlay transparency (0=invisible, 1=opaque).

    Returns:
        BGR image with colored mask overlay.
    """
    overlay = image.copy()
    # Color the foreground region
    overlay[mask == 255] = (
        np.array(color) * alpha + overlay[mask == 255] * (1 - alpha)
    ).astype(np.uint8)
    return overlay


def create_side_by_side(
    original: np.ndarray,
    result: np.ndarray,
) -> np.ndarray:
    """
    Create a side-by-side comparison of original and result.

    Args:
        original: Original BGR image.
        result: Processed BGR image (must match original dimensions).

    Returns:
        BGR image showing both side by side.
    """
    # Handle BGRA result by converting to BGR for display
    if result.shape[2] == 4:
        # Create checkerboard pattern for transparency
        h, w = result.shape[:2]
        checker = np.zeros((h, w, 3), dtype=np.uint8)
        block = 10
        for i in range(0, h, block):
            for j in range(0, w, block):
                if (i // block + j // block) % 2 == 0:
                    checker[i:i+block, j:j+block] = [200, 200, 200]
                else:
                    checker[i:i+block, j:j+block] = [255, 255, 255]

        alpha = result[:, :, 3:4].astype(np.float32) / 255.0
        bgr = result[:, :, :3].astype(np.float32)
        display = (bgr * alpha + checker.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
    else:
        display = result

    return np.hstack([original, display])
