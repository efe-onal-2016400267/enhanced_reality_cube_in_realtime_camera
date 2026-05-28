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

# user click function
def click_event(event, x, y, flags, params):
  
    # checking for left mouse clicks 
    if event == cv.EVENT_LBUTTONDOWN: 
  
        # displaying the coordinates 
        # on the Shell 
        grand_corners.append(np.array([x, y]))
        print(x, ' ', y) 
  
        # displaying the coordinates 
        # on the image window 
        font = cv.FONT_HERSHEY_SIMPLEX 
        cv.putText(gray_manual, str(x) + ',' +
                    str(y), (x,y), font, 
                    1, (255, 0, 0), 2) 
        cv.imshow('gray', gray_manual)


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

    color_list = [(0,0,225), (255, 255, 102), (102,204,0), (127,0,255), (255, 51, 153), (192, 192, 192)]
    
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
    # img_points_manual.append(manual_corners)

    # Draw and display the corners
    cv.drawChessboardCorners(img, (9,6), manual_corners, 1)
    cv.imshow('image', img)
    cv.waitKey(1000)
    return manual_corners
    


# driver function
if __name__=="__main__": 

    global grand_corners
    global img_points_manual
    grand_corners = []
    img_points_manual = []

  
    print("Please select the corners.")
    # termination criteria
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # prepare object points, here we multiply with 250 mm, length of each cell
    objp = np.zeros((6*9,3), np.float32)
    objp[:,:2] = np.mgrid[0:9,0:6].T.reshape(-1,2) * 250

    # Arrays to store object points and image points from all the images.
    objpoints = [] # 3d point in real world space
    imgpoints = [] # 2d points in image plane.

    images = glob.glob('./efe_pictures/*.jpg')

    for fname in images[:3]:
        grand_corners = []
        img = cv.imread(fname)
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

        # Find the chess board corners
        ret, corners = cv.findChessboardCorners(gray, (9,6), None)

        gray_manual = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        
        # displaying the image 
        cv.imshow('gray', gray_manual) 
        
        # setting mouse handler for the image 
        # and calling the click_event() function 
        cv.setMouseCallback('gray', click_event) 
        
        # wait for a key to be pressed to exit 
        cv.waitKey(0) 
        
        # close the window 
        cv.destroyAllWindows()

        manual_cornerns = interpolation(grand_corners, img)

        objpoints.append(objp)

        imgpoints.append(manual_cornerns)

        # Draw and display the corners
        cv.drawChessboardCorners(img, (9,6), manual_cornerns, ret)
        cv.imshow('img', img)
        cv.waitKey(1000)
        
        #break

    cv.destroyAllWindows()

    # Built-in calibration
    ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, gray_manual.shape[::-1], None, None)
    print("efe")

