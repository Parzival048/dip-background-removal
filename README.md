# Web-Based Background Removal System using Advanced Image Segmentation

A **Digital Image Processing** mini-project that implements classical DIP techniques to remove or replace image backgrounds — without any deep learning models.

## Features

- **Upload** any image (PNG, JPG, BMP, TIFF, WebP)
- **Remove background** to transparent PNG
- **Replace background** with solid color or custom image
- **Tune parameters** via interactive sidebar controls
- **Debug mode** to visualize every intermediate processing step
- **Compare** Otsu vs Adaptive vs HSV segmentation methods side-by-side
- **Performance metrics** — see processing time for each run

---

## Setup & Installation

### Prerequisites

- Python 3.9 or higher
- pip package manager

### Install

```bash
cd dip-background-removal
pip install -r requirements.txt
```

### Run

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

---

## Architecture

```
dip-background-removal/
├── app.py                  # Streamlit web application (UI + pipeline orchestration)
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── modules/
│   ├── __init__.py
│   ├── preprocessing.py    # Image loading, resizing, CLAHE, Gaussian blur, HSV conversion
│   ├── segmentation.py     # Otsu, adaptive, HSV thresholding, mask combination, watershed, GrabCut
│   ├── morphology.py       # Opening, closing, dilation, erosion operations
│   └── extraction.py       # Background removal/replacement, mask overlay visualization
├── assets/                 # Sample/test images (optional)
├── uploads/                # Uploaded images (auto-created, gitignored)
└── outputs/                # Processing results (auto-created, gitignored)
```

### Module Responsibilities

| Module | Purpose |
|--------|---------|
| `preprocessing.py` | Prepares raw images: resize, grayscale, HSV conversion, CLAHE enhancement, Gaussian blur |
| `segmentation.py` | Core segmentation: Otsu thresholding, adaptive thresholding, HSV color segmentation, mask combination, watershed, GrabCut |
| `morphology.py` | Mask cleanup: morphological opening (noise removal), closing (hole filling), dilation, erosion |
| `extraction.py` | Output generation: transparent PNG, solid color replacement, custom background, overlay visualization |

---

## Processing Pipeline — Flow Diagram

```
┌─────────────────────┐
│   Upload Image       │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   PREPROCESSING      │
│  ┌───────────────┐   │
│  │ Resize        │   │
│  │ → Grayscale   │   │
│  │ → HSV Convert │   │
│  │ → CLAHE       │   │
│  │ → Gauss Blur  │   │
│  └───────────────┘   │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   SEGMENTATION       │
│  ┌───────┐ ┌──────┐ │
│  │ Otsu  │ │Adapt.│ │
│  └───┬───┘ └──┬───┘ │
│      │        │      │
│  ┌───┴────────┴───┐  │
│  │  HSV Color Seg │  │
│  └───────┬────────┘  │
│          │           │
│  ┌───────▼────────┐  │
│  │ Combine Masks  │  │
│  │(weighted vote) │  │
│  └───────┬────────┘  │
└──────────┼──────────┘
           │
           ▼
┌─────────────────────┐
│   MORPHOLOGY         │
│  Opening → Closing   │
│  (noise)   (holes)   │
└─────────┬───────────┘
           │
           ▼
┌─────────────────────┐
│   WATERSHED          │
│  Sure FG + Sure BG   │
│  → Distance Transform│
│  → Marker-based      │
│    region growing     │
└─────────┬───────────┘
           │
           ▼
┌─────────────────────┐
│   GRABCUT (optional) │
│  Iterative graph-cut │
│  refinement          │
└─────────┬───────────┘
           │
           ▼
┌─────────────────────┐
│   OUTPUT             │
│  • Transparent PNG   │
│  • Solid color BG    │
│  • Custom image BG   │
└─────────────────────┘
```

---

## Algorithms Used — DIP Syllabus Mapping

### 1. Image Enhancement

| Technique | Implementation | Syllabus Concept |
|-----------|---------------|-----------------|
| CLAHE | `preprocessing.py → apply_clahe()` | Histogram equalization, contrast enhancement |
| Gaussian Blur | `preprocessing.py → apply_gaussian_blur()` | Spatial filtering, noise reduction |

### 2. Thresholding

| Technique | Implementation | Syllabus Concept |
|-----------|---------------|-----------------|
| Otsu's Method | `segmentation.py → otsu_threshold()` | Global thresholding, automatic threshold selection |
| Adaptive Thresholding | `segmentation.py → adaptive_threshold()` | Local/adaptive thresholding |

### 3. Color Space Processing

| Technique | Implementation | Syllabus Concept |
|-----------|---------------|-----------------|
| HSV Conversion | `preprocessing.py → to_hsv()` | Color space transformations |
| HSV Segmentation | `segmentation.py → hsv_color_segmentation()` | Color-based region segmentation |

### 4. Morphological Operations

| Technique | Implementation | Syllabus Concept |
|-----------|---------------|-----------------|
| Opening | `morphology.py → morphological_opening()` | Erosion + dilation, noise removal |
| Closing | `morphology.py → morphological_closing()` | Dilation + erosion, hole filling |
| Dilation | `morphology.py → dilate()` | Region expansion |
| Erosion | `morphology.py → erode()` | Region shrinking |
| Structuring Elements | `morphology.py → get_kernel()` | Ellipse, rectangle, cross kernels |

### 5. Segmentation

| Technique | Implementation | Syllabus Concept |
|-----------|---------------|-----------------|
| Weighted Mask Voting | `segmentation.py → combine_masks()` | Multi-method fusion |
| Watershed | `segmentation.py → watershed_segmentation()` | Marker-based region growing, distance transform |
| GrabCut | `segmentation.py → grabcut_refinement()` | Iterative graph-cut optimization |

### 6. Image Representation

| Technique | Implementation | Syllabus Concept |
|-----------|---------------|-----------------|
| Grayscale Conversion | `preprocessing.py → to_grayscale()` | Single-channel intensity representation |
| Alpha Channel Masking | `extraction.py → apply_mask_transparent()` | Image compositing, transparency |
| Image Blending | `extraction.py → apply_mask_solid_color()` | Weighted pixel combination |

---

## UI Controls

| Control | Range | Default | Purpose |
|---------|-------|---------|---------|
| Enable CLAHE | on/off | on | Toggle contrast enhancement |
| CLAHE Clip Limit | 1.0–10.0 | 2.0 | Control contrast amplification |
| Gaussian Kernel | 1–15 | 5 | Blur strength (noise reduction) |
| Max Dimension | 256–2048 | 1024 | Processing resolution limit |
| Threshold Method | 4 options | Combined | Select segmentation approach |
| Adaptive Block Size | 3–31 | 11 | Local neighborhood for adaptive threshold |
| HSV Saturation Min | 0–255 | 40 | Color-based foreground detection |
| HSV Value Min | 0–255 | 40 | Brightness-based foreground detection |
| Morph Kernel Size | 1–15 | 5 | Structuring element size |
| Opening Iterations | 0–5 | 2 | Noise removal strength |
| Closing Iterations | 0–5 | 2 | Hole filling strength |
| Enable GrabCut | on/off | off | Toggle iterative refinement |
| Output Mode | 3 options | Transparent | Background replacement type |
| Show Intermediates | on/off | off | Debug visualization |
| Show Comparison | on/off | off | Method comparison view |

---

## Known Limitations

1. **Similar foreground/background colors**: When the foreground and background have very similar colors and textures, all classical methods struggle. The HSV segmentation may fail to distinguish regions with low saturation differences.

2. **Complex/cluttered backgrounds**: Highly textured backgrounds (foliage, fabric patterns) may not be cleanly separated. Watershed can over-segment in these cases.

3. **Fine details**: Hair, fur, and thin structures are difficult to preserve with morphological operations, which tend to erode fine edges.

4. **Transparency and semi-transparency**: Glass, smoke, and translucent objects are not handled (binary mask limitation).

5. **Single foreground assumption**: The pipeline assumes one dominant foreground object. Multiple disjoint objects may produce inconsistent results.

6. **Lighting dependency**: Strong shadows can be classified as background. CLAHE helps but cannot fully compensate for extreme lighting variations.

7. **Processing time**: GrabCut adds significant processing time (5–15 seconds for large images). Watershed alone is much faster.

8. **No learning**: Unlike deep learning approaches, this system cannot learn from examples. Each image is processed independently using fixed algorithmic rules and user-tuned parameters.

---

## Sample Test Images

For best results, try images with:
- Clear contrast between subject and background (portraits, product photos)
- Relatively uniform backgrounds (studio shots, sky backgrounds)
- Good lighting with minimal shadows

The application includes parameter tuning to handle various conditions — use the sidebar sliders to adjust for your specific image.

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | >= 1.30.0 | Web UI framework |
| opencv-python-headless | >= 4.8.0 | Image processing (classical DIP) |
| numpy | >= 1.24.0 | Array operations |
| Pillow | >= 10.0.0 | Image format support |

---

## License

Academic project — for educational purposes.
