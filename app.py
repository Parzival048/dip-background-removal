"""
Web-Based Background Removal System using Advanced Image Segmentation.

A Streamlit application implementing classical Digital Image Processing
techniques for foreground extraction and background removal/replacement.

Techniques used:
- CLAHE, Gaussian filtering, Otsu/adaptive thresholding
- HSV color segmentation, morphological operations
- Watershed segmentation, GrabCut refinement

No deep learning models are used.
"""

import time
import io
import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from modules.preprocessing import preprocess
from modules.segmentation import (
    otsu_threshold,
    adaptive_threshold,
    hsv_color_segmentation,
    combine_masks,
    watershed_segmentation,
    grabcut_refinement,
)
from modules.morphology import refine_mask
from modules.extraction import (
    apply_mask_transparent,
    apply_mask_solid_color,
    apply_mask_custom_background,
    create_mask_overlay,
)

# --- Page Configuration ---
st.set_page_config(
    page_title="DIP Background Removal",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Directories ---
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Allowed image file types
ALLOWED_EXTENSIONS = ["png", "jpg", "jpeg", "bmp", "tiff", "webp"]


def load_image(uploaded_file) -> np.ndarray:
    """Load uploaded file into OpenCV BGR format with validation."""
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode the uploaded image. Please try a different file.")
    return image


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to RGB for Streamlit display."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def encode_png(image: np.ndarray) -> bytes:
    """Encode image as PNG bytes for download."""
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Failed to encode image as PNG.")
    return buffer.tobytes()


def main():
    # --- Header ---
    st.title("Web-Based Background Removal System")
    st.markdown(
        """
        **Digital Image Processing Mini-Project**

        Upload an image to remove or replace its background using classical DIP techniques:
        CLAHE, Gaussian filtering, Otsu/adaptive thresholding, HSV segmentation,
        morphological operations, watershed segmentation, and optional GrabCut refinement.
        """
    )

    # =============================
    # SIDEBAR CONTROLS
    # =============================
    st.sidebar.header("Processing Parameters")

    # --- Preprocessing ---
    st.sidebar.subheader("1. Preprocessing")
    enable_clahe = st.sidebar.checkbox("Enable CLAHE", value=True,
        help="Contrast Limited Adaptive Histogram Equalization improves local contrast.")
    clahe_clip = st.sidebar.slider("CLAHE Clip Limit", 1.0, 10.0, 2.0, 0.5,
        help="Higher values increase contrast but may amplify noise.")
    gaussian_kernel = st.sidebar.slider("Gaussian Blur Kernel", 1, 15, 5, 2,
        help="Larger kernel = more smoothing. Must be odd.")
    max_dimension = st.sidebar.slider("Max Image Dimension", 256, 2048, 1024, 128,
        help="Images larger than this will be downscaled for processing speed.")

    # --- Segmentation ---
    st.sidebar.subheader("2. Segmentation")
    threshold_method = st.sidebar.selectbox(
        "Thresholding Method",
        ["Combined (Otsu + Adaptive + HSV)", "Otsu Only", "Adaptive Only", "HSV Only"],
        help="Method used for initial foreground/background separation."
    )
    adaptive_block = st.sidebar.slider("Adaptive Threshold Block Size", 3, 31, 11, 2,
        help="Size of local neighborhood for adaptive thresholding.")
    adaptive_constant = st.sidebar.slider("Adaptive Threshold Constant", -10, 10, 2, 1,
        help="Constant subtracted from the local mean.")

    # --- HSV Range ---
    st.sidebar.subheader("3. HSV Color Range")
    hsv_s_min = st.sidebar.slider("Min Saturation", 0, 255, 40, 5,
        help="Minimum saturation to consider as foreground.")
    hsv_v_min = st.sidebar.slider("Min Value (Brightness)", 0, 255, 40, 5,
        help="Minimum brightness to consider as foreground.")

    # --- Morphology ---
    st.sidebar.subheader("4. Morphology")
    morph_kernel = st.sidebar.slider("Morphology Kernel Size", 1, 15, 5, 2,
        help="Size of structuring element for opening/closing.")
    morph_shape = st.sidebar.selectbox("Kernel Shape", ["ellipse", "rect", "cross"])
    opening_iters = st.sidebar.slider("Opening Iterations", 0, 5, 2,
        help="More iterations = more noise removal (may lose detail).")
    closing_iters = st.sidebar.slider("Closing Iterations", 0, 5, 2,
        help="More iterations = more hole filling.")

    # --- Watershed ---
    st.sidebar.subheader("5. Watershed")
    watershed_kernel = st.sidebar.slider("Watershed Morph Kernel", 1, 15, 3, 2,
        help="Kernel size for distance transform in watershed.")

    # --- GrabCut ---
    st.sidebar.subheader("6. GrabCut Refinement")
    enable_grabcut = st.sidebar.checkbox("Enable GrabCut", value=False,
        help="Iterative graph-cut refinement. Improves results but slower.")
    grabcut_iters = st.sidebar.slider("GrabCut Iterations", 1, 10, 5,
        help="More iterations = better refinement but slower processing.")

    # --- Output Mode ---
    st.sidebar.subheader("7. Output Mode")
    output_mode = st.sidebar.selectbox(
        "Background Option",
        ["Transparent (PNG)", "Solid Color", "Custom Background Image"]
    )
    bg_color = (255, 255, 255)
    bg_image_file = None
    if output_mode == "Solid Color":
        color_hex = st.sidebar.color_picker("Background Color", "#FFFFFF")
        # Convert hex to BGR
        r = int(color_hex[1:3], 16)
        g = int(color_hex[3:5], 16)
        b = int(color_hex[5:7], 16)
        bg_color = (b, g, r)
    elif output_mode == "Custom Background Image":
        bg_image_file = st.sidebar.file_uploader(
            "Upload Background Image", type=ALLOWED_EXTENSIONS, key="bg_upload"
        )

    # --- Debug Mode ---
    st.sidebar.subheader("8. Debug / Visualization")
    show_intermediates = st.sidebar.checkbox("Show Intermediate Steps", value=False,
        help="Display masks from each pipeline stage for debugging.")
    show_comparison = st.sidebar.checkbox("Show Method Comparison", value=False,
        help="Compare Otsu vs Adaptive vs HSV segmentation results.")

    # =============================
    # MAIN AREA - IMAGE UPLOAD
    # =============================
    uploaded_file = st.file_uploader(
        "Upload an image", type=ALLOWED_EXTENSIONS,
        help="Supported formats: PNG, JPG, JPEG, BMP, TIFF, WebP"
    )

    if uploaded_file is None:
        st.info("Please upload an image to begin processing.")
        # Show sample instructions
        with st.expander("How to use this application"):
            st.markdown("""
            1. **Upload** an image using the file uploader above
            2. **Adjust** parameters in the sidebar to tune the segmentation
            3. Click **Process Image** to run the pipeline
            4. **Download** the result using the download button

            **Tips for best results:**
            - Images with good contrast between foreground and background work best
            - Adjust the HSV saturation/value minimums for different lighting conditions
            - Enable GrabCut for complex images (slower but more accurate)
            - Use the debug mode to see intermediate processing steps
            """)
        return

    # Load and display original image
    try:
        image_bgr = load_image(uploaded_file)
    except ValueError as e:
        st.error(str(e))
        return

    st.subheader("Original Image")
    col_orig, col_info = st.columns([2, 1])
    with col_orig:
        st.image(bgr_to_rgb(image_bgr), use_container_width=True)
    with col_info:
        h, w = image_bgr.shape[:2]
        st.markdown(f"""
        **Image Info:**
        - Dimensions: {w} x {h} px
        - Channels: {image_bgr.shape[2]}
        - File: {uploaded_file.name}
        - Size: {uploaded_file.size / 1024:.1f} KB
        """)

    # =============================
    # PROCESSING
    # =============================
    if st.button("Process Image", type="primary", use_container_width=True):
        start_time = time.time()
        progress = st.progress(0, text="Starting pipeline...")

        # --- Step 1: Preprocessing ---
        progress.progress(10, text="Step 1/8: Preprocessing...")
        preprocessed = preprocess(
            image_bgr,
            max_dim=max_dimension,
            enable_clahe=enable_clahe,
            clahe_clip_limit=clahe_clip,
            gaussian_kernel=gaussian_kernel,
        )
        resized = preprocessed["resized"]
        blurred = preprocessed["blurred"]
        hsv_img = preprocessed["hsv"]

        if show_intermediates:
            st.subheader("Preprocessing Results")
            cols = st.columns(4)
            cols[0].image(bgr_to_rgb(resized), caption="Resized", use_container_width=True)
            cols[1].image(preprocessed["grayscale"], caption="Grayscale", use_container_width=True)
            cols[2].image(preprocessed["enhanced"], caption="CLAHE Enhanced", use_container_width=True)
            cols[3].image(blurred, caption="Gaussian Blurred", use_container_width=True)

        # --- Step 2: Initial Segmentation ---
        progress.progress(25, text="Step 2/8: Thresholding...")
        otsu_mask = otsu_threshold(blurred)
        adapt_mask = adaptive_threshold(blurred, block_size=adaptive_block, constant=adaptive_constant)
        hsv_mask = hsv_color_segmentation(
            hsv_img,
            lower_bound=np.array([0, hsv_s_min, hsv_v_min]),
            upper_bound=np.array([180, 255, 255]),
        )

        # --- Method Comparison ---
        if show_comparison:
            st.subheader("Segmentation Method Comparison")
            comp_cols = st.columns(3)
            comp_cols[0].image(otsu_mask, caption="Otsu Thresholding", use_container_width=True)
            comp_cols[1].image(adapt_mask, caption="Adaptive Thresholding", use_container_width=True)
            comp_cols[2].image(hsv_mask, caption="HSV Color Segmentation", use_container_width=True)

        # --- Step 3: Combine Masks ---
        progress.progress(35, text="Step 3/8: Combining masks...")
        if threshold_method == "Otsu Only":
            combined = otsu_mask
        elif threshold_method == "Adaptive Only":
            combined = adapt_mask
        elif threshold_method == "HSV Only":
            combined = hsv_mask
        else:
            combined = combine_masks(
                [otsu_mask, adapt_mask, hsv_mask],
                weights=[0.35, 0.30, 0.35],
                threshold=0.4,
            )

        if show_intermediates:
            st.subheader("Combined Mask")
            st.image(combined, caption="After mask combination", use_container_width=True)

        # --- Step 4: Morphological Refinement ---
        progress.progress(50, text="Step 4/8: Morphological refinement...")
        refined = refine_mask(
            combined,
            kernel_size=morph_kernel,
            kernel_shape=morph_shape,
            opening_iterations=opening_iters,
            closing_iterations=closing_iters,
        )

        if show_intermediates:
            st.subheader("Morphologically Refined Mask")
            st.image(refined, caption="After opening + closing", use_container_width=True)

        # --- Step 5: Watershed Segmentation ---
        progress.progress(65, text="Step 5/8: Watershed segmentation...")
        watershed_mask, sure_fg, sure_bg = watershed_segmentation(
            resized, refined, morph_kernel_size=watershed_kernel
        )

        if show_intermediates:
            st.subheader("Watershed Segmentation")
            ws_cols = st.columns(3)
            ws_cols[0].image(sure_fg, caption="Sure Foreground", use_container_width=True)
            ws_cols[1].image(sure_bg, caption="Sure Background", use_container_width=True)
            ws_cols[2].image(watershed_mask, caption="Watershed Result", use_container_width=True)

        # --- Step 6: GrabCut Refinement (optional) ---
        if enable_grabcut:
            progress.progress(80, text="Step 6/8: GrabCut refinement...")
            final_mask = grabcut_refinement(resized, watershed_mask, iterations=grabcut_iters)
        else:
            progress.progress(80, text="Step 6/8: Skipping GrabCut...")
            final_mask = watershed_mask

        if show_intermediates:
            st.subheader("Final Mask")
            overlay = create_mask_overlay(resized, final_mask)
            mask_cols = st.columns(2)
            mask_cols[0].image(final_mask, caption="Final Binary Mask", use_container_width=True)
            mask_cols[1].image(bgr_to_rgb(overlay), caption="Mask Overlay", use_container_width=True)

        # --- Step 7: Apply Background ---
        progress.progress(90, text="Step 7/8: Generating output...")
        if output_mode == "Transparent (PNG)":
            result = apply_mask_transparent(resized, final_mask)
        elif output_mode == "Solid Color":
            result = apply_mask_solid_color(resized, final_mask, color=bg_color)
        elif output_mode == "Custom Background Image":
            if bg_image_file is not None:
                bg_bytes = np.asarray(bytearray(bg_image_file.read()), dtype=np.uint8)
                bg_img = cv2.imdecode(bg_bytes, cv2.IMREAD_COLOR)
                if bg_img is not None:
                    result = apply_mask_custom_background(resized, final_mask, bg_img)
                else:
                    st.warning("Could not decode background image. Using transparent output.")
                    result = apply_mask_transparent(resized, final_mask)
            else:
                st.warning("No background image uploaded. Using transparent output.")
                result = apply_mask_transparent(resized, final_mask)
        else:
            result = apply_mask_transparent(resized, final_mask)

        # --- Step 8: Display Results ---
        elapsed = time.time() - start_time
        progress.progress(100, text=f"Done! Processing time: {elapsed:.2f}s")

        st.subheader("Result")
        result_cols = st.columns(2)
        with result_cols[0]:
            st.image(bgr_to_rgb(resized), caption="Original (resized)", use_container_width=True)
        with result_cols[1]:
            st.image(bgr_to_rgb(result), caption="Background Removed", use_container_width=True)

        # --- Performance Metrics ---
        st.markdown(f"""
        **Processing Metrics:**
        - Total time: **{elapsed:.2f} seconds**
        - Image size: {resized.shape[1]} x {resized.shape[0]} px
        - Pipeline: Preprocessing → Thresholding → Morphology → Watershed{' → GrabCut' if enable_grabcut else ''}
        """)

        # --- Download ---
        png_bytes = encode_png(result)
        st.download_button(
            label="Download Result (PNG)",
            data=png_bytes,
            file_name="background_removed.png",
            mime="image/png",
            type="primary",
            use_container_width=True,
        )

        # Save output
        output_path = os.path.join(OUTPUT_DIR, "last_result.png")
        cv2.imwrite(output_path, result)


if __name__ == "__main__":
    main()
