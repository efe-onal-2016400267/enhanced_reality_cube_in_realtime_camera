# Enhanced Reality Cube in Real-Time Camera

---

## 📌 Overview

This project is a passion-driven exploration into **Real-Time Computer Vision, Camera Calibration, and Interactive Augmented Reality (AR)**. The goal is to bridge the gap between the physical world and virtual elements by calibrating a camera using a physical chessboard pattern and projecting a dynamic, interactive 3D cube onto it in real-time.

The system is split into two primary phases:
1. **Offline Geometric Camera Calibration**: A robust calibration pipeline that uses automatic corner detection as well as a custom manual annotation interface with linear grid interpolation for challenging, highly-distorted, or low-contrast images.
2. **Online Augmented Reality (AR) Rendering**: Real-time projection of a 3D coordinate frame and an interactive 3D cube onto the chessboard. The top face of the cube dynamically changes color in the HSV space based on its 3D position, distance, and orientation relative to the camera.

---

## 🚀 Key Features

* **Real-Time Live Video AR Tracking**: Smooth, low-latency chessboard tracking and 3D cube projection directly from a live webcam feed.
* **Interactive HSV-to-BGR Cube Rendering**: The virtual cube reacts dynamically to its environment—changing color based on its distance, tilt angle, and horizontal translation relative to the camera.
* **Adaptive Image Enhancement & Parameter Optimization**: Integrated **CLAHE** (Contrast Limited Adaptive Histogram Equalization), Gaussian Blur, and Canny Edge Detection, optimized via a custom grid search to maximize corner detection rates and minimize reprojection error.
* **3D Camera Trajectory & Pose Visualization**: Interactive 3D visualization of the camera's spatial positions and viewing directions relative to the chessboard plane.
* **Hybrid Corner Detection**: A seamless fallback mechanism that allows manual annotation of the four outer corners of the chessboard, automatically interpolating the remaining internal grid coordinates.

---

## 📂 Repository Structure

```bash
├── camera_params/             # Saved camera calibration parameters (.npz files)
│   ├── calib_1_camera_params.npz  # Calibration Run 1: All 25 training images
│   ├── calib_2_camera_params.npz  # Calibration Run 2: 10 automatic images
│   ├── calib_3_camera_params.npz  # Calibration Run 3: 5 automatic images
│   └── img_points_sep.npz         # Separated image points for 3D visualization
├── final_photos/              # Dataset of 25 training images + test images
├── src/
│   ├── automatic.py           # Standard automatic chessboard corner detection
│   ├── manual.py              # Manual corner selection and linear interpolation interface
│   ├── offline.py             # Main offline calibration script running Runs 1, 2, and 3
│   ├── online.py              # Online AR rendering (static test image & live webcam feed)
│   ├── choice_6.py            # 3D visualization of camera positions relative to the chessboard
│   ├── clahe.py               # CLAHE and Sobel filter experimentation
│   ├── grid_search.py         # Grid search for optimal image enhancement parameters
│   ├── photo_renamer.py       # Utility script to rename captured dataset photos
│   └── compvis_scrap.ipynb    # Jupyter notebook for prototyping and scratchpad work
├── requirements.txt           # Project dependencies
└── README.md                  # Project documentation
```

---

## 🛠️ Installation & Setup

### Prerequisites
Ensure you have Python 3.8+ installed. Install the required dependencies using the provided `requirements.txt` file:

```bash
pip install -r requirements.txt
```

#### `requirements.txt` Contents:
```text
numpy>=1.21.0
opencv-python>=4.5.0
matplotlib>=3.4.0
```

### Dataset Preparation
Place your chessboard training images in the `final_photos/` directory.
* The chessboard used in this project has an internal grid size of **9x6** corners.
* Each square has a physical size of **25 mm**.

---

## 🚀 How to Run

### 1. Offline Camera Calibration
To run the complete offline calibration pipeline (which executes all three calibration runs and saves the parameters to `camera_params/`):

```bash
python src/offline.py
```

* **Run 1**: Calibrates using all 25 training images (including manual annotations for images where automatic detection fails).
* **Run 2**: Calibrates using only 10 images where corners are found automatically.
* **Run 3**: Calibrates using only 5 out of the 10 images from Run 2.

#### Manual Annotation Interface:
When an image's corners cannot be detected automatically, a window will open. 
1. Click the **four outer corners** of the chessboard in a consistent order (e.g., top-left, bottom-left, bottom-right, top-right).
2. Press any key to trigger the **bilinear interpolation** which automatically generates the remaining 50 internal corner coordinates.

---

### 2. Online Augmented Reality Rendering
To project the 3D axes and the dynamic AR cube onto a test image or a live webcam feed:

```bash
python src/online.py
```

* **Static Test**: Projects the cube onto `photo45_test.jpg` using the calibration matrices from all three runs.
* **Live Webcam Feed**: Opens your webcam, detects the chessboard in real-time, projects the dynamic cube, and saves the output to `choive_1_video.avi`. Press `e` to exit.

---

### 3. 3D Camera Position Visualization
To visualize the 3D positions and orientations of the camera relative to the chessboard for all 25 training images:

```bash
python src/choice_6.py
```
This script generates an interactive 3D Matplotlib plot showing:
* The chessboard plane at $Z = 0$.
* Blue dots representing the camera's optical center for each image.
* Blue vectors indicating the camera's viewing direction.

---

### 4. Parameter Tuning & Grid Search
To perform a grid search over CLAHE clip limits, tile sizes, and Gaussian blur kernels to maximize corner detection rate and minimize reprojection error:

```bash
python src/grid_search.py
```

---

## 📐 Technical Details

### A. Manual Corner Interpolation
When automatic detection fails, the user provides the 4 extreme corners of the chessboard grid. The system performs linear interpolation along the outer edges:
$$\mathbf{p}(t) = (1-t)\mathbf{p}_1 + t\mathbf{p}_2$$
It then interpolates across the grid lines to generate a full $9 \times 6$ grid of image points, matching the format of OpenCV's `findChessboardCorners`.

### B. Dynamic HSV-to-BGR Cube Rendering
To make the AR rendering interactive, the top face of the cube changes color dynamically based on its spatial relationship to the camera:
1. **Value (Brightness)**: Mapped to the distance between the camera and the cube's center.
   $$\text{Distance} = \|\mathbf{t}_{\text{vec}} + \mathbf{p}_{\text{top\_center}}\|_2$$
   As the chessboard moves further away, the top face dims.
2. **Saturation**: Mapped to the tilt angle of the chessboard relative to the camera's optical axis.
   $$\theta = \arccos\left(\frac{\mathbf{n}_{\text{chess}} \cdot \mathbf{v}_{\text{camera}}}{\|\mathbf{n}_{\text{chess}}\| \|\mathbf{v}_{\text{camera}}\|}\right)$$
   The saturation decreases (fades to white) as the tilt angle increases beyond $45^\circ$.
3. **Hue**: Mapped to the horizontal ($X$) translation of the chessboard relative to the camera, creating a rainbow transition as the board slides left and right.

### C. Camera Position Reconstruction
To plot the camera positions in the world coordinate system (where the chessboard is at $Z=0$), we invert the extrinsic transformation:
$$\mathbf{X}_{\text{world}} = \mathbf{R}^{-1} \mathbf{K}^{-1} \mathbf{x}_{\text{image\_homogeneous}} - \mathbf{R}^{-1} \mathbf{t}_{\text{vec}}$$
For the camera center, this simplifies to:
$$\mathbf{C}_{\text{world}} = -\mathbf{R}^T \mathbf{t}_{\text{vec}}$$

---

## 📊 Results & Outputs

* **Calibration Parameters**: Saved in `camera_params/` as compressed NumPy arrays containing the intrinsic matrix ($K$), distortion coefficients ($D$), and extrinsic vectors ($R_{\text{vec}}, T_{\text{vec}}$).
* **AR Video**: Saved as `choive_1_video.avi` showing smooth real-time tracking and rendering of the virtual cube.
* **Reprojection Error**: Optimized using CLAHE preprocessing to achieve minimal error across all runs.

---

## 👥 Authors & Contributors

* **Arda Canser Adalı**
* **Efe Önal**
