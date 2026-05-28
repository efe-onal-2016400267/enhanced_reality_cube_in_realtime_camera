import numpy as np
import cv2 as cv
import glob
import re

# termination criteria
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# prepare object points, here we multiply with 250 mm, length of each cell
# Chessboard size (9 columns, 7 rows of internal corners)
CHESSBOARD_SIZE = (9, 6)
SQUARE_SIZE = 25  # Size of each square in millimeters

# Prepare object points (3D points in real world space)
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE

# Arrays to store object points and image points from all the images.
objpoints = [] # 3d point in real world space
imgpoints = [] # 2d points in image plane.

# Lists for manual corner detection
grand_corners = []

# since our data is small, we can use one more list to hold the img points in separate lists
img_points_sep = []

# user click function
def click_event(event, x, y, flags, params):
    # checking for left mouse clicks 
    if event == cv.EVENT_LBUTTONDOWN: 
  
        # displaying the coordinates 
        # on the Shell 
        grand_corners.append(np.array([x, y])) 
  
        # displaying the coordinates 
        # on the image window 
        font = cv.FONT_HERSHEY_SIMPLEX 
        cv.putText(gray, str(x) + ',' +
                    str(y), (x,y), font, 
                    1, (255, 0, 0), 2) 
        cv.imshow('gray', gray)


# function that calculates the interpolated points between two points
def single_interpolation(p1, p2, n):
    x_s = np.linspace(p1[0], p2[0], n)
    y_s = np.linspace(p1[1], p2[1], n)

    return x_s, y_s
    

# interpolation function
# # TODO: Do we need to turn the img into gray and refine it with cornerSubPix?
def interpolation(grand_corners, img):
    manual_corners = []
    grid_coords = []
    
    # interpolate short edges with different colors
    x_2_3, y_2_3 = single_interpolation(grand_corners[1], grand_corners[2], 6)
    x_1_4, y_1_4 = single_interpolation(grand_corners[0], grand_corners[3], 6)

    # draw the circles on the img
    for i in range(len(x_2_3)):
        # interpolate each long line with the associated color
        x_s, y_s = single_interpolation((x_1_4[i], y_1_4[i]), (x_2_3[i], y_2_3[i]), 9)
        for m in range(len(x_s)):
            grid_coords.append((int(x_s[m]), int(y_s[m])))
            manual_corners.append(np.array([int(x_s[m]), int(y_s[m])], np.float32))

    manual_corners = np.array(manual_corners)

    # Draw and display the corners
    cv.drawChessboardCorners(img, (9,6), manual_corners, 1)
    cv.imshow('image', img)
    cv.waitKey(1000)
    return manual_corners

# main function that orchestrates corner detection and calibration.
# We call this function 3 times for the 3 offline runs.
def run_calibration(images, run_id):
    fnames = []
    for fname in images:
        img = cv.imread(fname)
        fnames.append(fname)
        global gray
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        gray = cv.GaussianBlur(gray, (5,5), 0)  # Reduce noise


        # Detect chessboard corners
        ret, corners = cv.findChessboardCorners(gray, CHESSBOARD_SIZE, 
                                                cv.CALIB_CB_ADAPTIVE_THRESH + 
                                                cv.CALIB_CB_FAST_CHECK + 
                                                cv.CALIB_CB_NORMALIZE_IMAGE)

        # If found, add object points, image points (after refining them)
        if not ret:
            global grand_corners
            grand_corners = []
            # displaying the image 
            cv.imshow('gray', gray) 
            
            # setting mouse handler for the image 
            # and calling the click_event() function 
            cv.setMouseCallback('gray', click_event) 
            
            # wait for a key to be pressed to exit 
            cv.waitKey(0) 
            
            # close the window 
            cv.destroyAllWindows()

            manual_cornerns = interpolation(grand_corners, img).reshape(54, 1, 2)
            objpoints.append(objp)
            imgpoints.append(manual_cornerns)
            img_points_sep.append(manual_cornerns)

            # Draw and display the corners
            cv.drawChessboardCorners(img, (9,6), manual_cornerns, ret)
            cv.imshow('img', img)
        else:
            objpoints.append(objp)

            corners2 = cv.cornerSubPix(gray,corners, (11,11), (-1,-1), criteria)
            imgpoints.append(corners2)
            img_points_sep.append(corners2)

            # Draw and display the corners
            cv.drawChessboardCorners(img, (9,6), corners2, ret)
            cv.imshow('img', img)
            cv.waitKey(1000)


    cv.destroyAllWindows()

    # Built-in calibration
    ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
    np.savez(f"./camera_params/{run_id}_camera_params.npz", dist= dist, camera_matrix=mtx, rvecs=rvecs, tvecs=tvecs, )

    # write the separated image points list to file.
    if run_id == "calib_2":
        np_img_points_sep = np.array(img_points_sep)
        np.savez(f"./camera_params/img_points_sep.npz", dist=dist, mtx=mtx, np_img_points_sep=np_img_points_sep, images=np.array(fnames))
    return mtx, dist


# Run 1: Use all 25 images.
all_images = glob.glob('./final_photos/*.jpg')
pattern = re.compile(r"^(?!.*test).*\.jpg") # all jpg's that do not contain 'test' in their name
all_25_images =  [f for f in all_images if pattern.search(f)]
pattern = re.compile(r"^(?!.*man).*\.jpg") # all images from training images that do not contain 'man' in their name
auto_10_images = [f for f in all_25_images if pattern.search(f)][:10]
auto_5_images = auto_10_images[:5]
mtx_6, dist_6 = run_calibration(all_25_images, "calib_1")

# We call the function for choice task 6
# camera_positions(all_25_images, mtx_6, dist_6)

# Arrays to store object points and image points from all the images.
objpoints = [] # 3d point in real world space
imgpoints = [] # 2d points in image plane.

# Lists for manual corner detection
grand_corners = []
img_points_manual = []
run_calibration(auto_10_images, "calib_2")
# Arrays to store object points and image points from all the images.
objpoints = [] # 3d point in real world space
imgpoints = [] # 2d points in image plane.

# Lists for manual corner detection
grand_corners = []
img_points_manual = []
run_calibration(auto_5_images, "calib_3")


#### Choice tasks 2 & 5
# Reprojection error calculation
def total_error(objpoints, imgpoints, rvecs, tvecs, mtx, dist):
    mean_error = 0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        error = cv.norm(imgpoints[i], imgpoints2, cv.NORM_L2)/len(imgpoints2)
        mean_error += error
    
    total = mean_error/len(objpoints)
    return total

# This function creates a good_image list if removing the image increases reprojection error.
def good_images(original_error, images, errors_variations):
    good_indexes = []
    good_image = []
    for image_key, error in errors_variations.items():
        if error > original_error:
            good_indexes.append(image_key)
    
    for i in good_indexes:
        good_image.append(images[i])
    return good_image

# Ehancing the chessboard for cohice task 5
# These parametrs are found by the grid search in choice_5_grid_search.py
def enhance_chessboard(image, w_edge):
    # Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
    clahe = cv.createCLAHE(clipLimit=1.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(image)

    ## Apply Gaussian Blur to reduce noise
    blurred = cv.GaussianBlur(enhanced, (7, 7), 0)

    if w_edge:
        # Use Canny Edge Detection to enhance corners
        edges = cv.Canny(image, 50, 150)

        # Optional: Morphological operations to enhance edges
        kernel = np.ones((3,3), np.uint8)
        processed_image = cv.dilate(edges, kernel, iterations=1)

        return processed_image
    
    else: 
        return blurred

# Iterate through the images removing one each time the loop executes.
# Find the good images and report the reprojection error differences.
def choice_2_5_error_comp():
    errors_variations = {}
    first_run = True
    last_run = False
    PREPRO = True
    for i in range(-1, len(all_images)+1):
        if first_run:
            images_variation = all_images
        elif i == len(all_images):
            images_variation = good_images(original_error, all_images, errors_variations)
            last_run = True
        else:
            images_variation = all_images[:i] + all_images[i+1:]

        # Termination criteria for refining detected corners
        criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        # Prepare object points (3D points in real world space)
        objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)

        objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE

        # Lists to store object points and image points
        objpoints = []  # 3D points
        imgpoints = []  # 2D points
        
        for fname in images_variation:
            img = cv.imread(fname)

            if img is None:
                print(f"Error loading image: {fname}. Skipping...")
                continue

            gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            if PREPRO:
                gray = enhance_chessboard(gray, False)


            # Detect chessboard corners
            ret, corners = cv.findChessboardCorners(gray, CHESSBOARD_SIZE, 
                                                    cv.CALIB_CB_ADAPTIVE_THRESH + 
                                                    cv.CALIB_CB_FAST_CHECK + 
                                                    cv.CALIB_CB_NORMALIZE_IMAGE)

            if not ret:
                if PREPRO:
                    gray = enhance_chessboard(gray, True)
                    ret, corners = cv.findChessboardCorners(gray, CHESSBOARD_SIZE, cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_FAST_CHECK + cv.CALIB_CB_NORMALIZE_IMAGE)
                    if not ret: 
                        continue
                else:
                    continue

            # Refine detected corners
            corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

            objpoints.append(objp)
            imgpoints.append(corners2)
            
            ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

        print(f"Successfully detected chessboards in {len(objpoints)} images.")
        error = total_error(objpoints, imgpoints, rvecs, tvecs, mtx, dist)
        if first_run:
            print(f"Successfully detected chessboards in {len(objpoints)} images.")
            print("first_round, initial error is: {}".format(error))
            original_error = error
            first_run = False
        elif last_run:
            print("last round, final error is: {}".format(error))
        else:
            errors_variations[i] = error
        

    print("error variations in different iterations: {}".format(errors_variations))

choice_2_5_error_comp()