"""
Extraction Module for Background Removal Pipeline.

Applies the final segmentation mask to produce output images:
- Transparent background (BGRA PNG)
- Solid color background replacement
- Custom image background replacement
- Soft-edge blending for professional results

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
    """
    bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = mask
    return bgra


def apply_mask_solid_color(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple = (255, 255, 255),
) -> np.ndarray:
    """
    Replace background with a solid color using soft alpha blending.
    """
    background = np.full_like(image, color, dtype=np.uint8)
    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
    result = (image.astype(np.float32) * mask_3ch +
              background.astype(np.float32) * (1.0 - mask_3ch))
    return result.astype(np.uint8)


def apply_mask_custom_background(
    image: np.ndarray,
    mask: np.ndarray,
    background_image: np.ndarray,
) -> np.ndarray:
    """
    Replace background with a custom image using soft alpha blending.
    """
    h, w = image.shape[:2]
    bg_resized = cv2.resize(background_image, (w, h), interpolation=cv2.INTER_AREA)
    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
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
    """
    overlay = image.copy()
    # Support feathered (non-binary) masks: blend proportionally to mask intensity
    fg = mask > 0
    if fg.any():
        mask_weight = mask[fg].astype(np.float32) / 255.0
        blend = alpha * mask_weight[:, np.newaxis]
        overlay[fg] = (
            np.array(color) * blend + overlay[fg] * (1 - blend)
        ).astype(np.uint8)
    return overlay


def create_side_by_side(
    original: np.ndarray,
    result: np.ndarray,
) -> np.ndarray:
    """Create a side-by-side comparison of original and result."""
    if result.shape[2] == 4:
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
