import numpy as np
import cv2 as cv
import glob
from itertools import product

# This function finds the clahe, blur, and edge detection parameters
def enhance_grid(img, clip, tile, blur):
    
    # Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
    clahe = cv.createCLAHE(clipLimit=clip, tileGridSize= tile)
    enhanced = clahe.apply(img)

    ## Apply Gaussian Blur to reduce noise
    blurred = cv.GaussianBlur(enhanced, (blur, blur), 0)

    # Use Canny Edge Detection to enhance corners
    edges = cv.Canny(blurred, 50, 150)

    ## Optional: Morphological operations to enhance edges
    kernel = np.ones((3, 3), np.uint8)
    processed_image = cv.dilate(edges, kernel, iterations=1)

    return blurred

# Reprojection error calculation
def total_error(objpoints, imgpoints, rvecs, tvecs, mtx, dist):
    mean_error = 0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        error = cv.norm(imgpoints[i], imgpoints2, cv.NORM_L2)/len(imgpoints2)
        mean_error += error
    
    total = mean_error/len(objpoints)
    return total


# Grid search for best parameters.
clip_limits = [1.0, 3.0, 5.0, 7.0, 9.0]
tile_sizes = [(2,2), (4,4), (8,8), (12,12), (16,16)]
blur_sizes = [3, 5, 7]

best_params = None
best_success_rate = 0
best_error = 1

# Chessboard size (9 columns, 7 rows of internal corners)
CHESSBOARD_SIZE = (9, 6)
SQUARE_SIZE = 25  # Size of each square in millimeters (change as needed)

# Load images
images = glob.glob('/Users/ardacanseradali/Documents/compvision/boards/*.jpg')

PREPRO = True
loop = 1
if not images:
    print("No images found! Ensure chessboard images are in the directory.")

for clip, tile, blur in product(clip_limits, tile_sizes, blur_sizes):
    success_count = 0
    print("New Loop Num: {}".format(loop))
    loop+=1

    # Termination criteria for refining detected corners
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    
    # Prepare object points (3D points in real world space)
    objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE

    # Lists to store object points and image points
    objpoints = []  # 3D points
    imgpoints = []  # 2D points
    for fname in images:
        img = cv.imread(fname)
        
        if img is None:
            print(f"Error loading image: {fname}. Skipping...")
            continue

        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        
        if PREPRO:
            gray = enhance_grid(gray, clip, tile, blur)

        # Detect chessboard corners
        ret, corners = cv.findChessboardCorners(gray, CHESSBOARD_SIZE, 
                                                cv.CALIB_CB_ADAPTIVE_THRESH + 
                                                cv.CALIB_CB_FAST_CHECK + 
                                                cv.CALIB_CB_NORMALIZE_IMAGE)
        if ret:
            success_count += 1

        else:
            #print(f"Chessboard NOT found in {fname}. Skipping...")
            continue

        # Refine detected corners
        corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        objpoints.append(objp)
        imgpoints.append(corners2)

        ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
    
    success_rate = success_count / len(images)
    error = total_error(objpoints, imgpoints)
    print(f"Params: CLAHE({clip}, {tile}) | Blur({blur}) → Error: {error:.4f}")
    
    if error < best_error:
        best_error = error
        best_params = (clip, tile, blur)


print(f"Best Parameters: {best_params} with success rate {best_success_rate:.4f}")
