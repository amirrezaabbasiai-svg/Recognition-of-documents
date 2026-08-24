# 📄 Document Recognition & Perspective Correction Scanner

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.8+" />
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/NumPy-Array_Processing-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Algorithm-GrabCut_%2B_Homography-orange?style=for-the-badge" alt="Computer Vision Algorithms" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="MIT License" />
</p>

---

## 📖 Overview

**Recognition-of-documents** is a high-precision computer vision pipeline built with **OpenCV** and **NumPy** that automatically detects, isolates, and rectifies documents, ID cards, receipts, or papers captured at skewed angles.

By combining **GrabCut background segmentation**, **morphological filtering**, **Canny edge detection**, **Douglas-Peucker polygon approximation**, and **4-point perspective warp transformation (Homography)**, it transforms distorted camera snapshots into flat, properly-aligned, top-down digital scans.

---

## ✨ Key Features

- 📐 **Automatic Document Boundary Detection**:
  - Automatically isolates the paper document from cluttered tables and complex background surfaces.
  - Utilizes **GrabCut segmentation** (`cv2.grabCut`) to separate document foreground from ambient background artifacts.

- 🧹 **Morphological Noise Suppression**:
  - Employs multi-iteration morphological closing (`cv2.MORPH_CLOSE`) to bridge text voids and smooth interior document texture.
  - Applies elliptical structuring elements (`cv2.MORPH_ELLIPSE`) during edge dilation to preserve smooth corner transitions.

- 🔍 **Douglas-Peucker 4-Corner Extraction**:
  - Uses Gaussian smoothing to suppress sensor noise.
  - Automatically iterates through ranked contour areas and computes polygonal approximations (`cv2.approxPolyDP`) to isolate the 4 vertices of the page.

- 🔄 **Smart 4-Point Homography & Perspective Warping**:
  - Automatically sorts detected vertices into Top-Left (TL), Top-Right (TR), Bottom-Right (BR), and Bottom-Left (BL).
  - Dynamically calculates true target scan dimensions using Euclidean distance formulas.
  - Computes the $3 \times 3$ perspective transformation matrix (`cv2.getPerspectiveTransform`) and warps the image with bilinear interpolation (`cv2.INTER_LINEAR`).

- ⚡ **Resolution-Adaptive Processing**:
  - Automatically scales images exceeding 1080px to optimize execution speed while preserving critical structural fidelity.

---

## 🏗️ Processing Pipeline

```
 ┌────────────────────────────────────────────────────────┐
 │            1. Input Image Ingestion (e.g. e.jpg)       │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │            2. Resolution Downscaling (< 1080px)        │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │            3. Morphological Closing (3 iterations)     │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │            4. GrabCut Foreground Extraction            │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │    5. Gaussian Blur (11x11) + Canny Edge Detection     │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │  6. Elliptical Dilation + Contour Area Ranking         │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │   7. Douglas-Peucker 4-Point Polygon Approximation     │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │       8. Vertex Coordinate Ordering (TL, TR, BR, BL)   │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │  9. Euclidean Aspect Ratio & Homography Matrix Warp    │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │          10. Rectified Top-Down Output (output.jpg)    │
 └────────────────────────────────────────────────────────┘
```

---

## 📁 Repository Structure

```plaintext
Recognition-of-documents/
├── check.py            # Main document detection and perspective correction script
├── requirements.txt    # Python dependencies (OpenCV, NumPy, Matplotlib)
├── e.jpg               # Input image (place your document photo here)
├── output.jpg          # Generated rectified document scan
└── README.md           # Project documentation
```

---

## ⚙️ Prerequisites & Setup

### 1. Requirements
- **Python 3.8+**
- Webcam or image files (`.jpg`, `.png`, `.jpeg`, `.webp`)

---

### 2. Installation Steps

#### Step 1: Clone the Repository
```bash
git clone https://github.com/amirrezaabbasiai-svg/Recognition-of-documents.git
cd Recognition-of-documents
```

#### Step 2: Create and Activate Virtual Environment
**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

#### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

*(Or install directly: `pip install opencv-python numpy matplotlib`)*

---

## 🚀 How to Run

1. Place your target document image in the repository folder named **`e.jpg`** (or change the filename on line 5 of `check.py`).
2. Run the script:
   ```bash
   python check.py
   ```
3. The script will:
   - Perform background removal and corner detection.
   - Compute the homography transformation.
   - Save the rectified document scan to **`output.jpg`**.
   - Open a preview window showing the output (press any key to close).

---

## 🧩 Algorithmic & Mathematical Breakdown

### 1. Four-Point Vertex Ordering Algorithm
The `order_points(pts)` algorithm guarantees that vertices are mapped consistently regardless of camera angle or rotation:

```python
def order_points(pts):
    rect = np.zeros((4, 2), dtype='float32')
    pts = np.array(pts, dtype='float32')
    
    # Top-Left has smallest sum (x + y), Bottom-Right has largest sum
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]       # Top-Left (TL)
    rect[2] = pts[np.argmax(s)]       # Bottom-Right (BR)
    
    # Top-Right has smallest difference (y - x), Bottom-Left has largest difference
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]    # Top-Right (TR)
    rect[3] = pts[np.argmax(diff)]    # Bottom-Left (BL)
    
    return rect.astype('int').tolist()
```

### 2. Dynamic Aspect Ratio Estimation
To prevent stretching or distortion, the target width and height are computed via Euclidean distances between opposite corners:

$$\text{Width} = \max\left(\sqrt{(x_{\text{br}}-x_{\text{bl}})^2 + (y_{\text{br}}-y_{\text{bl}})^2}, \; \sqrt{(x_{\text{tr}}-x_{\text{tl}})^2 + (y_{\text{tr}}-y_{\text{tl}})^2}\right)$$

$$\text{Height} = \max\left(\sqrt{(x_{\text{tr}}-x_{\text{br}})^2 + (y_{\text{tr}}-y_{\text{br}})^2}, \; \sqrt{(x_{\text{tl}}-x_{\text{bl}})^2 + (y_{\text{tl}}-y_{\text{bl}})^2}\right)$$

### 3. Perspective Warp Transformation (Homography)
A $3 \times 3$ transformation matrix $H$ maps the sorted quadrilateral source coordinates $[(x_1, y_1), (x_2, y_2), (x_3, y_3), (x_4, y_4)]$ to the destination rectangle $[(0,0), (W, 0), (W, H), (0, H)]$:

$$\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} = H \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$

---

## 💡 Best Practices for High Accuracy

- **High Contrast**: Place light documents on a dark background (or dark cards on a light background).
- **Uniform Lighting**: Avoid harsh flash reflections and heavy diagonal shadows across document borders.
- **Unobstructed View**: Ensure all 4 outer corners of the document are visible inside the image frame.

---

## ❓ Troubleshooting & FAQs

<details>
<summary><b>1. Error: <code>FileNotFoundError: e.jpg not found</code>?</b></summary>
Ensure an image named <code>e.jpg</code> exists in the root folder, or update line 5 of <code>check.py</code> to point to your image path.
</details>

<details>
<summary><b>2. Running on a headless server (e.g. Docker, WSL, remote VM)?</b></summary>
Headless environments cannot display GUI windows with <code>cv2.imshow</code>. Comment out the display calls at the end of <code>check.py</code>:
<pre><code># cv2.imshow("Result", final)
# cv2.waitKey(0)
# cv2.destroyAllWindows()</code></pre>
The script will still generate and save <code>output.jpg</code> directly to disk.
</details>

<details>
<summary><b>3. Document corners not detected accurately?</b></summary>
Adjust the polygon approximation sensitivity factor <code>epsilon</code>:
<pre><code>epsilon = 0.02 * cv2.arcLength(c, True)  # Try values between 0.015 and 0.035</code></pre>
</details>

---

## 🗺️ Roadmap

- [ ] Add command-line argument parser (`--input`, `--output`, `--preview`).
- [ ] Add real-time live webcam document scanning mode.
- [ ] Integrate OCR engine (Tesseract / EasyOCR) for direct text extraction.
- [ ] Add adaptive thresholding / binarization filters for enhanced black-and-white document readability.

---

## 📄 License

This project is open-source and licensed under the [MIT License](LICENSE).
