"""
Web-Based Background Removal System using Advanced Image Segmentation.

A Streamlit application implementing classical Digital Image Processing
techniques for foreground extraction and background removal/replacement.

Pipeline: GrabCut (primary) + saliency + thresholding + watershed + morphology.
No deep learning models are used.
"""

import time
import os

import cv2
import numpy as np
import streamlit as st

from modules.preprocessing import preprocess
from modules.segmentation import (
    otsu_threshold,
    adaptive_threshold,
    hsv_color_segmentation,
    combine_masks,
    watershed_segmentation,
    grabcut_with_rect,
    grabcut_with_mask,
    compute_saliency_map,
    estimate_rect_from_mask,
)
from modules.morphology import refine_mask, professional_refine, keep_largest_contour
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


def run_pipeline(
    image_bgr: np.ndarray,
    preprocessed: dict,
    pipeline_mode: str,
    grabcut_iters: int,
    grabcut_margin: float,
    threshold_method: str,
    adaptive_block: int,
    adaptive_constant: int,
    hsv_s_min: int,
    hsv_v_min: int,
    morph_kernel: int,
    morph_shape: str,
    opening_iters: int,
    closing_iters: int,
    watershed_kernel: int,
    enable_second_grabcut: bool,
    second_grabcut_iters: int,
    feather_radius: int,
    show_intermediates: bool,
    show_comparison: bool,
) -> np.ndarray:
    """
    Run the full segmentation pipeline and return the final mask.
    Supports two modes:
    - GrabCut-First: GrabCut with auto-rect -> morphology -> optional refinement
    - Hybrid: thresholding -> morphology -> watershed -> GrabCut refinement
    """
    resized = preprocessed["resized"]
    blurred = preprocessed["blurred"]
    hsv_img = preprocessed["hsv"]
    bilateral = preprocessed["bilateral"]

    intermediates = {}

    if pipeline_mode == "GrabCut-First (Recommended)":
        # === PRIMARY MODE: Saliency-guided GrabCut ===

        progress_text = st.empty()

        # Step 1: Compute saliency map with border prior
        progress_text.text("Step 1/6: Computing saliency map...")
        saliency_mask, saliency_raw = compute_saliency_map(resized)

        if show_intermediates:
            st.subheader("Saliency Analysis")
            sal_cols = st.columns(2)
            sal_cols[0].image(saliency_raw, caption="Saliency Map (raw)", use_container_width=True)
            sal_cols[1].image(saliency_mask, caption="Saliency Mask (Otsu)", use_container_width=True)

        # Step 2: Use saliency mask to directly initialize GrabCut (mask mode)
        # This gives GrabCut pixel-level foreground/background hints
        progress_text.text("Step 2/6: GrabCut with saliency-guided mask...")
        gc_mask_from_saliency = grabcut_with_mask(
            bilateral, saliency_mask, iterations=grabcut_iters
        )

        if show_intermediates:
            st.subheader("GrabCut (Saliency-Initialized)")
            gc_cols = st.columns(2)
            gc_cols[0].image(gc_mask_from_saliency, caption="GrabCut Mask", use_container_width=True)
            gc_overlay = create_mask_overlay(resized, gc_mask_from_saliency)
            gc_cols[1].image(bgr_to_rgb(gc_overlay), caption="GrabCut Overlay", use_container_width=True)

        # Step 3: Also run GrabCut with rectangle for comparison/combination
        progress_text.text("Step 3/6: GrabCut with auto-rectangle...")
        smart_rect = estimate_rect_from_mask(
            saliency_mask, padding=20, margin_ratio=grabcut_margin,
        )
        gc_mask_from_rect = grabcut_with_rect(
            bilateral, rect=smart_rect, iterations=grabcut_iters,
        )

        if show_intermediates:
            st.subheader("GrabCut (Rectangle-Initialized)")
            gc2_cols = st.columns(2)
            gc2_cols[0].image(gc_mask_from_rect, caption="GrabCut-Rect Mask", use_container_width=True)
            gc2_overlay = create_mask_overlay(resized, gc_mask_from_rect)
            gc2_cols[1].image(bgr_to_rgb(gc2_overlay), caption="GrabCut-Rect Overlay", use_container_width=True)

        # Step 4: Intersect both GrabCut results for conservative foreground
        # Pixels must be foreground in BOTH methods to be kept
        progress_text.text("Step 4/6: Combining segmentation results...")
        combined = combine_masks(
            [gc_mask_from_saliency, gc_mask_from_rect, saliency_mask],
            weights=[0.45, 0.35, 0.20],
            threshold=0.5,
        )

        # Step 5: Professional morphological refinement
        progress_text.text("Step 5/6: Morphological refinement...")
        refined = professional_refine(
            combined,
            kernel_size=morph_kernel,
            kernel_shape=morph_shape,
            opening_iterations=opening_iters,
            closing_iterations=closing_iters,
            keep_largest=True,
            fill_interior=True,
            feather=feather_radius,
        )

        if show_intermediates:
            st.subheader("Morphological Refinement")
            morph_cols = st.columns(3)
            morph_cols[0].image(combined, caption="Combined Masks", use_container_width=True)
            morph_cols[1].image(refined, caption="After Professional Refine", use_container_width=True)
            ref_overlay = create_mask_overlay(resized, refined)
            morph_cols[2].image(bgr_to_rgb(ref_overlay), caption="Refined Overlay", use_container_width=True)

        # Step 6: Optional second GrabCut pass for final polish
        if enable_second_grabcut:
            progress_text.text("Step 6/6: Final GrabCut refinement pass...")
            final_mask = grabcut_with_mask(
                bilateral, refined, iterations=second_grabcut_iters
            )
            final_mask = professional_refine(
                final_mask,
                kernel_size=morph_kernel,
                kernel_shape=morph_shape,
                opening_iterations=1,
                closing_iterations=1,
                keep_largest=True,
                fill_interior=True,
                feather=feather_radius,
            )
        else:
            progress_text.text("Step 6/6: Finalizing...")
            final_mask = refined

        progress_text.empty()

    else:
        # === HYBRID MODE: Thresholding -> Morphology -> Watershed -> GrabCut ===
        progress_text = st.empty()

        # Step 1: Thresholding
        progress_text.text("Step 1/6: Thresholding...")
        otsu_mask = otsu_threshold(blurred)
        adapt_mask = adaptive_threshold(blurred, block_size=adaptive_block, constant=adaptive_constant)
        hsv_mask = hsv_color_segmentation(
            hsv_img,
            lower_bound=np.array([0, hsv_s_min, hsv_v_min]),
            upper_bound=np.array([180, 255, 255]),
        )

        if show_comparison:
            st.subheader("Segmentation Method Comparison")
            comp_cols = st.columns(3)
            comp_cols[0].image(otsu_mask, caption="Otsu", use_container_width=True)
            comp_cols[1].image(adapt_mask, caption="Adaptive", use_container_width=True)
            comp_cols[2].image(hsv_mask, caption="HSV Color", use_container_width=True)

        # Step 2: Combine masks
        progress_text.text("Step 2/6: Combining masks...")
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

        # Step 3: Morphological refinement
        progress_text.text("Step 3/6: Morphological refinement...")
        refined = refine_mask(
            combined, kernel_size=morph_kernel, kernel_shape=morph_shape,
            opening_iterations=opening_iters, closing_iterations=closing_iters,
        )

        if show_intermediates:
            st.subheader("Morphologically Refined")
            st.image(refined, caption="After opening + closing", use_container_width=True)

        # Step 4: Watershed
        progress_text.text("Step 4/6: Watershed segmentation...")
        ws_mask, sure_fg, sure_bg = watershed_segmentation(
            resized, refined, morph_kernel_size=watershed_kernel
        )

        if show_intermediates:
            st.subheader("Watershed")
            ws_cols = st.columns(3)
            ws_cols[0].image(sure_fg, caption="Sure Foreground", use_container_width=True)
            ws_cols[1].image(sure_bg, caption="Sure Background", use_container_width=True)
            ws_cols[2].image(ws_mask, caption="Watershed Result", use_container_width=True)

        # Step 5: GrabCut refinement with mask
        if enable_second_grabcut:
            progress_text.text("Step 5/6: GrabCut refinement...")
            gc_refined = grabcut_with_mask(
                bilateral, ws_mask, iterations=second_grabcut_iters
            )
        else:
            gc_refined = ws_mask

        # Step 6: Professional cleanup
        progress_text.text("Step 6/6: Final cleanup...")
        final_mask = professional_refine(
            gc_refined,
            kernel_size=morph_kernel,
            kernel_shape=morph_shape,
            opening_iterations=1,
            closing_iterations=2,
            keep_largest=True,
            fill_interior=True,
            feather=feather_radius,
        )

        progress_text.empty()

    if show_intermediates:
        st.subheader("Final Mask")
        final_cols = st.columns(2)
        final_cols[0].image(final_mask, caption="Final Binary Mask", use_container_width=True)
        overlay = create_mask_overlay(resized, final_mask)
        final_cols[1].image(bgr_to_rgb(overlay), caption="Final Overlay", use_container_width=True)

    return final_mask


def main():
    # --- Header ---
    st.title("Web-Based Background Removal System")
    st.markdown(
        """
        **Digital Image Processing Mini-Project**

        Upload an image to remove or replace its background using classical DIP techniques.
        Uses GrabCut, saliency detection, watershed, morphological operations, and more.
        *No deep learning models — only classical computer vision.*
        """
    )

    # =============================
    # SIDEBAR CONTROLS
    # =============================
    st.sidebar.header("Processing Parameters")

    # --- Pipeline Mode ---
    st.sidebar.subheader("Pipeline Mode")
    pipeline_mode = st.sidebar.selectbox(
        "Segmentation Strategy",
        ["GrabCut-First (Recommended)", "Hybrid (Threshold + Watershed)"],
        help="GrabCut-First works best for real photos. Hybrid is better for simple/synthetic images."
    )

    # --- Preprocessing ---
    st.sidebar.subheader("1. Preprocessing")
    enable_clahe = st.sidebar.checkbox("Enable CLAHE", value=True,
        help="Contrast Limited Adaptive Histogram Equalization improves local contrast.")
    clahe_clip = st.sidebar.slider("CLAHE Clip Limit", 1.0, 10.0, 2.0, 0.5)
    gaussian_kernel = st.sidebar.slider("Gaussian Blur Kernel", 1, 15, 5, 2)
    max_dimension = st.sidebar.slider("Max Image Dimension", 256, 2048, 800, 64,
        help="Lower = faster processing. 800 is good for most photos.")

    # --- GrabCut Settings ---
    st.sidebar.subheader("2. GrabCut")
    grabcut_iters = st.sidebar.slider("GrabCut Iterations", 3, 15, 8,
        help="More iterations = better accuracy but slower. 8 is a good default.")
    grabcut_margin = st.sidebar.slider("Foreground Margin", 0.01, 0.20, 0.05, 0.01,
        help="How much border to exclude as definite background. Smaller = tighter crop.")

    # --- Thresholding (for hybrid mode) ---
    if pipeline_mode == "Hybrid (Threshold + Watershed)":
        st.sidebar.subheader("3. Thresholding")
        threshold_method = st.sidebar.selectbox(
            "Method", ["Combined (Otsu + Adaptive + HSV)", "Otsu Only", "Adaptive Only", "HSV Only"]
        )
        adaptive_block = st.sidebar.slider("Adaptive Block Size", 3, 31, 11, 2)
        adaptive_constant = st.sidebar.slider("Adaptive Constant", -10, 10, 2, 1)
        hsv_s_min = st.sidebar.slider("Min Saturation", 0, 255, 40, 5)
        hsv_v_min = st.sidebar.slider("Min Value", 0, 255, 40, 5)
        watershed_kernel = st.sidebar.slider("Watershed Kernel", 1, 15, 3, 2)
    else:
        threshold_method = "Combined (Otsu + Adaptive + HSV)"
        adaptive_block = 11
        adaptive_constant = 2
        hsv_s_min = 40
        hsv_v_min = 40
        watershed_kernel = 3

    # --- Morphology ---
    st.sidebar.subheader("4. Morphology")
    morph_kernel = st.sidebar.slider("Kernel Size", 3, 15, 5, 2)
    morph_shape = st.sidebar.selectbox("Kernel Shape", ["ellipse", "rect", "cross"])
    opening_iters = st.sidebar.slider("Opening Iterations", 0, 5, 1,
        help="Noise removal. Keep low to preserve detail.")
    closing_iters = st.sidebar.slider("Closing Iterations", 0, 5, 2,
        help="Hole filling. Higher = smoother mask.")

    # --- Refinement ---
    st.sidebar.subheader("5. Refinement")
    enable_second_grabcut = st.sidebar.checkbox("Second GrabCut Pass", value=True,
        help="Refine the mask with a second GrabCut iteration using mask initialization.")
    second_grabcut_iters = st.sidebar.slider("Refinement Iterations", 1, 10, 5)
    feather_radius = st.sidebar.slider("Edge Feather Radius", 0, 15, 3, 1,
        help="Smooth the mask edges. 0 = sharp edges, higher = softer.")

    # --- Output Mode ---
    st.sidebar.subheader("6. Output Mode")
    output_mode = st.sidebar.selectbox(
        "Background Option",
        ["Transparent (PNG)", "Solid Color", "Custom Background Image"]
    )
    bg_color = (255, 255, 255)
    bg_image_file = None
    if output_mode == "Solid Color":
        color_hex = st.sidebar.color_picker("Background Color", "#FFFFFF")
        r = int(color_hex[1:3], 16)
        g = int(color_hex[3:5], 16)
        b = int(color_hex[5:7], 16)
        bg_color = (b, g, r)
    elif output_mode == "Custom Background Image":
        bg_image_file = st.sidebar.file_uploader(
            "Upload Background Image", type=ALLOWED_EXTENSIONS, key="bg_upload"
        )

    # --- Debug ---
    st.sidebar.subheader("7. Debug")
    show_intermediates = st.sidebar.checkbox("Show Intermediate Steps", value=False)
    show_comparison = st.sidebar.checkbox("Show Method Comparison", value=False)

    # =============================
    # MAIN AREA
    # =============================
    uploaded_file = st.file_uploader(
        "Upload an image", type=ALLOWED_EXTENSIONS,
        help="Supported: PNG, JPG, JPEG, BMP, TIFF, WebP"
    )

    if uploaded_file is None:
        st.info("Please upload an image to begin processing.")
        with st.expander("How to use this application"):
            st.markdown("""
            1. **Upload** an image using the file uploader above
            2. **Adjust** parameters in the sidebar (defaults work well for most photos)
            3. Click **Process Image** to run the pipeline
            4. **Download** the result

            **Tips for best results:**
            - **GrabCut-First mode** (default) works best for portraits and product photos
            - Enable **Second GrabCut Pass** for complex backgrounds (enabled by default)
            - Adjust **Foreground Margin** if the subject is cut off (decrease) or too much background remains (increase)
            - Enable **Show Intermediate Steps** to debug the pipeline
            """)
        return

    # Load and display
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

        # Preprocessing
        preprocessed = preprocess(
            image_bgr,
            max_dim=max_dimension,
            enable_clahe=enable_clahe,
            clahe_clip_limit=clahe_clip,
            gaussian_kernel=gaussian_kernel,
        )
        resized = preprocessed["resized"]

        if show_intermediates:
            st.subheader("Preprocessing Results")
            cols = st.columns(4)
            cols[0].image(bgr_to_rgb(resized), caption="Resized", use_container_width=True)
            cols[1].image(preprocessed["grayscale"], caption="Grayscale", use_container_width=True)
            cols[2].image(preprocessed["enhanced"], caption="CLAHE Enhanced", use_container_width=True)
            cols[3].image(preprocessed["edges"], caption="Canny Edges", use_container_width=True)

        # Run pipeline
        final_mask = run_pipeline(
            image_bgr=image_bgr,
            preprocessed=preprocessed,
            pipeline_mode=pipeline_mode,
            grabcut_iters=grabcut_iters,
            grabcut_margin=grabcut_margin,
            threshold_method=threshold_method,
            adaptive_block=adaptive_block,
            adaptive_constant=adaptive_constant,
            hsv_s_min=hsv_s_min,
            hsv_v_min=hsv_v_min,
            morph_kernel=morph_kernel,
            morph_shape=morph_shape,
            opening_iters=opening_iters,
            closing_iters=closing_iters,
            watershed_kernel=watershed_kernel,
            enable_second_grabcut=enable_second_grabcut,
            second_grabcut_iters=second_grabcut_iters,
            feather_radius=feather_radius,
            show_intermediates=show_intermediates,
            show_comparison=show_comparison,
        )

        # Apply background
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

        elapsed = time.time() - start_time

        # Display results
        st.subheader("Result")
        result_cols = st.columns(2)
        with result_cols[0]:
            st.image(bgr_to_rgb(resized), caption="Original (resized)", use_container_width=True)
        with result_cols[1]:
            st.image(bgr_to_rgb(result), caption="Background Removed", use_container_width=True)

        st.markdown(f"""
        **Processing Metrics:**
        - Total time: **{elapsed:.2f} seconds**
        - Image size: {resized.shape[1]} x {resized.shape[0]} px
        - Pipeline: {pipeline_mode}
        - GrabCut iterations: {grabcut_iters}{f' + {second_grabcut_iters} refinement' if enable_second_grabcut else ''}
        """)

        # Download
        png_bytes = encode_png(result)
        st.download_button(
            label="Download Result (PNG)",
            data=png_bytes,
            file_name="background_removed.png",
            mime="image/png",
            type="primary",
            use_container_width=True,
        )

        output_path = os.path.join(OUTPUT_DIR, "last_result.png")
        cv2.imwrite(output_path, result)


if __name__ == "__main__":
    main()
