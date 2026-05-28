import numpy as np
import cv2 as cv
import glob

# TODO for offline part:
# DONE 1. Print  this image (or use it on a tablet). Measure the size of each cell and figure out where you have to use this in your code. Not properly doing this, will not give you the full points
# While there is an OpenCV function that can find chessboard corners for you, this function sometimes fails. Therefore, you need to implement an interface that asks the user to manually provide the four corner points and that linearly interpolates all chessboard points from those coordinates. Tutorial for getting mouse click coordinates The output of your interface should be similar to that of the OpenCV function that finds the corner points automatically. Of course, a linear interpolation is not ideal if there are significant perspective effects. That's okay, and there is a choice task to address this issue.
# 2. With a camera or webcam, take 25 training images of the chessboard in different positions and orientations (rotated, tilted) in the image. Of these 25 images, there should be at least 5 images with the chessboard in view but where OpenCV could not detect the corners automatically. These images require manual annotation of the corner points. Take a final test image that has the chessboard tilted significantly, and close to the image border. For this image, the corner points have to be found automatically.
# 3. Implement the geometric-camera calibration using OpenCV functions (only for this assignment, you are allowed to use code available on the internet). Calibrate your camera (geometrically) using the training images from step 3. Make sure the function you use will not assume that the camera center is fixed but is estimated and ensure that the function will allow you to have different focal lengths in horizontal and vertical directions (check the flags). You will do three runs of calibration.
    # Run 1: use all 25 training images (including the images with manually provided corner points).
    # Run 2: use only ten images for which corner points were found automatically.
    # Run 3: use only five out of the ten images in Run 2.
    # In each run, you will calibrate the camera. After calibration, you will need the camera intrinsics (or cameraMatrix) and the camera extrinsics (for Assignment 2).

# termination criteria
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# prepare object points, here we multiply with 250 mm, length of each cell
objp = np.zeros((6*9,3), np.float32)
objp[:,:2] = np.mgrid[0:9,0:6].T.reshape(-1,2) * 250

# Arrays to store object points and image points from all the images.
objpoints = [] # 3d point in real world space
imgpoints = [] # 2d points in image plane.

images = glob.glob('./efe_pictures/*.jpg')

for fname in images:
    img = cv.imread(fname)
    cv.imshow('img', img)
    #cv.waitKey(10000)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    cv.imshow('img', gray)
    #cv.waitKey(10000)
    # Find the chess board corners
    ret, corners = cv.findChessboardCorners(gray, (9,6), None)

    # If found, add object points, image points (after refining them)
    if ret == True:
        objpoints.append(objp)

        corners2 = cv.cornerSubPix(gray,corners, (11,11), (-1,-1), criteria)
        imgpoints.append(corners2)

        # Draw and display the corners
        cv.drawChessboardCorners(img, (9,6), corners2, ret)
        cv.imshow('img', img)
        cv.waitKey(1000)

cv.destroyAllWindows()

# Built-in calibration
ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
print("efe")