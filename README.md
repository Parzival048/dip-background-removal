# Web-Based Background Removal System using Advanced Image Segmentation

A **Digital Image Processing** mini-project that implements classical DIP techniques to remove or replace image backgrounds — without any deep learning models.

## Features

- **Upload** any image (PNG, JPG, BMP, TIFF, WebP)
- **Remove background** to transparent PNG
- **Replace background** with solid color or custom image
- **Two pipeline modes**: GrabCut-First (recommended) and Hybrid (threshold + watershed)
- **Multi-pass GrabCut** with saliency-guided initialization for professional results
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
│   ├── preprocessing.py    # Resize, CLAHE, Gaussian blur, bilateral filter, Canny edges, HSV
│   ├── segmentation.py     # Saliency, GrabCut (rect + mask), Otsu, adaptive, HSV, watershed
│   ├── morphology.py       # Opening, closing, dilation, erosion, largest contour, hole fill, feathering
│   └── extraction.py       # Background removal/replacement, mask overlay visualization
├── assets/                 # Sample/test images (optional)
├── uploads/                # Uploaded images (auto-created, gitignored)
└── outputs/                # Processing results (auto-created, gitignored)
```

### Module Responsibilities

| Module | Purpose |
|--------|---------|
| `preprocessing.py` | Prepares raw images: resize, grayscale, HSV, CLAHE, Gaussian blur, bilateral filter, Canny edge detection |
| `segmentation.py` | Core segmentation: saliency map (border-prior), GrabCut (rect + mask modes), Otsu, adaptive, HSV, watershed |
| `morphology.py` | Mask cleanup: opening, closing, dilation, erosion, largest-contour selection, hole filling, edge feathering |
| `extraction.py` | Output generation: transparent PNG, solid color replacement, custom background, overlay visualization |

---

## Processing Pipeline — Flow Diagram

### GrabCut-First Mode (Recommended)

```
┌─────────────────────┐
│   Upload Image       │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   PREPROCESSING      │
│  Resize → Grayscale  │
│  → HSV → CLAHE       │
│  → Gauss Blur        │
│  → Bilateral Filter  │
│  → Canny Edges       │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  SALIENCY MAP        │
│  Color distance from │
│  border + center     │
│  prior → Otsu thresh │
└─────────┬───────────┘
          │
     ┌────┴────┐
     ▼         ▼
┌─────────┐ ┌──────────┐
│ GrabCut │ │ GrabCut  │
│ (mask   │ │ (rect    │
│  init)  │ │  init)   │
└────┬────┘ └────┬─────┘
     │           │
     └─────┬─────┘
           ▼
┌─────────────────────┐
│  COMBINE MASKS       │
│  Weighted voting     │
│  (0.45 / 0.35 / 0.2)│
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  PROFESSIONAL REFINE │
│  Opening → Closing   │
│  → Largest contour   │
│  → Fill holes        │
│  → Edge feathering   │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  SECOND GRABCUT PASS │
│  Mask-initialized    │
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

### Hybrid Mode (Threshold + Watershed)

```
Upload → Preprocessing → Thresholding (Otsu/Adaptive/HSV)
  → Combine Masks → Morphology → Watershed → GrabCut (optional) → Output
```

---

## Algorithms Used — DIP Syllabus Mapping

### 1. Image Enhancement

| Technique | Implementation | Syllabus Concept |
|-----------|---------------|-----------------|
| CLAHE | `preprocessing.py → apply_clahe()` | Histogram equalization, contrast enhancement |
| Gaussian Blur | `preprocessing.py → apply_gaussian_blur()` | Spatial filtering, noise reduction |
| Bilateral Filter | `preprocessing.py → apply_bilateral_filter()` | Edge-preserving smoothing |
| Canny Edge Detection | `preprocessing.py → detect_edges()` | Edge detection, gradient-based methods |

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
| Lab Color Distance | `segmentation.py → compute_saliency_map()` | Perceptual color distance, saliency detection |

### 4. Morphological Operations

| Technique | Implementation | Syllabus Concept |
|-----------|---------------|-----------------|
| Opening | `morphology.py → morphological_opening()` | Erosion + dilation, noise removal |
| Closing | `morphology.py → morphological_closing()` | Dilation + erosion, hole filling |
| Dilation | `morphology.py → dilate()` | Region expansion |
| Erosion | `morphology.py → erode()` | Region shrinking |
| Structuring Elements | `morphology.py → get_kernel()` | Ellipse, rectangle, cross kernels |
| Contour Analysis | `morphology.py → keep_largest_contour()` | Connected component analysis |
| Flood Fill | `morphology.py → fill_holes()` | Region filling, connectivity |

### 5. Segmentation

| Technique | Implementation | Syllabus Concept |
|-----------|---------------|-----------------|
| Saliency Detection | `segmentation.py → compute_saliency_map()` | Border-prior, center-prior, color contrast |
| Weighted Mask Voting | `segmentation.py → combine_masks()` | Multi-method fusion |
| Watershed | `segmentation.py → watershed_segmentation()` | Marker-based region growing, distance transform |
| GrabCut (rect init) | `segmentation.py → grabcut_with_rect()` | Iterative graph-cut optimization |
| GrabCut (mask init) | `segmentation.py → grabcut_with_mask()` | GMM-based foreground/background modeling |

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
| Pipeline Mode | 2 options | GrabCut-First | Select segmentation strategy |
| Enable CLAHE | on/off | on | Toggle contrast enhancement |
| CLAHE Clip Limit | 1.0–10.0 | 2.0 | Control contrast amplification |
| Gaussian Kernel | 1–15 | 5 | Blur strength (noise reduction) |
| Max Dimension | 256–2048 | 800 | Processing resolution limit |
| GrabCut Iterations | 3–15 | 8 | Accuracy vs speed tradeoff |
| Foreground Margin | 0.01–0.20 | 0.05 | Border exclusion for GrabCut rect |
| Morph Kernel Size | 3–15 | 5 | Structuring element size |
| Opening Iterations | 0–5 | 1 | Noise removal strength |
| Closing Iterations | 0–5 | 2 | Hole filling strength |
| Second GrabCut Pass | on/off | on | Extra refinement pass |
| Edge Feather Radius | 0–15 | 3 | Smooth mask edges |
| Output Mode | 3 options | Transparent | Background replacement type |
| Show Intermediates | on/off | off | Debug visualization |
| Show Comparison | on/off | off | Method comparison view |

---

## Known Limitations

1. **Complex outdoor backgrounds**: Trees, foliage, and highly textured backgrounds are challenging for all classical methods. The saliency map may struggle when the background is more colorful than the subject.

2. **Similar foreground/background colors**: When foreground and background have similar colors and textures, GrabCut's GMM models overlap and produce poor separation.

3. **Fine details**: Hair, fur, and thin structures are difficult to preserve with morphological operations, which tend to erode fine edges.

4. **Transparency and semi-transparency**: Glass, smoke, and translucent objects are not handled (binary mask limitation).

5. **Single foreground assumption**: The pipeline keeps only the largest connected component. Multiple disjoint foreground objects will be partially lost.

6. **Lighting dependency**: Strong shadows can be classified as foreground. CLAHE helps but cannot fully compensate for extreme lighting variations.

7. **Processing time**: Multi-pass GrabCut adds processing time (5–20 seconds for large images). Reduce GrabCut iterations or image dimension for faster results.

8. **No learning**: Unlike deep learning approaches (U2Net, SAM, etc.), this system cannot learn from examples. Each image is processed independently using fixed algorithmic rules.

---

## Tips for Best Results

- **Portraits & product photos** with relatively uniform backgrounds work best
- **GrabCut-First mode** (default) is recommended for real-world photos
- **Increase GrabCut iterations** (8–12) for complex images
- **Enable Second GrabCut Pass** (on by default) for better accuracy
- **Decrease Foreground Margin** if the subject extends to the image edges
- **Use debug mode** (Show Intermediate Steps) to understand what each stage is doing
- If results are poor, try the **Hybrid mode** with different thresholding methods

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
