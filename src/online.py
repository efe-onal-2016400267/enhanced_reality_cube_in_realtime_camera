import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

data_1 = np.load("./camera_params/calib_1_camera_params.npz")
mtx_1 = data_1["camera_matrix"]
rvecs_1 = data_1["rvecs"]
tvecs_1 = data_1["tvecs"]
dist_1 = data_1["dist"]
data_2 = np.load("./camera_params/calib_2_camera_params.npz")
mtx_2 = data_2["camera_matrix"]
rvecs_2 = data_2["rvecs"]
tvecs_2 = data_2["tvecs"]
dist_2 = data_2["dist"]
data_3 = np.load("./camera_params/calib_3_camera_params.npz")
mtx_3 = data_3["camera_matrix"]
rvecs_3 = data_3["rvecs"]
tvecs_3 = data_3["tvecs"]
dist_3 = data_3["dist"]

mtx_list = [mtx_1, mtx_2, mtx_3]
dist_list = [dist_1, dist_2, dist_3]

# convert hsv to bgr
def hsvtobgr(h, s, v):
    bgr_image = cv.cvtColor(np.uint8([[[h, s, v]]]), cv.COLOR_HSV2BGR)
    return (int(bgr_image[0][0][0]),int(bgr_image[0][0][1]),int(bgr_image[0][0][2]))

# Function to find the angle between two vectors in degrees
def calc_angle(v1, v2):
    v1_u = v1 / np.linalg.norm(v1)
    v2_u = v2 / np.linalg.norm(v2)
    return np.rad2deg(np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0)))


# Calculate HSV values
def hsv_calc(rvec, tvec, top_plane_center):
    # intensity via min-max scaling of distance. We get the distance from the tvec.
    distance = np.linalg.norm(tvec + top_plane_center) # tvec + top_plane_center gives the coordinates of the center of the top plane of the cube relative to the camera
    if distance > 4000:
        intensity = 0
    else:
        intensity = 255 - 255 * ((distance - 0) / (4000 - 0))
    
    print(f"dist: {distance}, intensity: {intensity}")

    # saturation
    # get full rotation matrix from Rodrigues form rvec
    R, _ = cv.Rodrigues(rvec)
    R_inv = np.linalg.inv(R)
    # chess board's z axis is its normal vector towards the camera
    chess_normal_vector = R_inv[:, 2]
    # camera axis
    camera_axis = np.array([0, 0, 1])
    angle = calc_angle(chess_normal_vector, camera_axis)

    if angle > 45:
        saturation = 0
    else:
        saturation = 255 - 255 * ((angle - 0) / (45 - 0))

    # hue
    # We give hue different values as the x coordinate of the chessboard relative to the camera changes.
    scaled_x = np.clip((tvec[0][0] - -500) / (500 - -500), 0, 1)
    # Map to the Hue range (0 to 179 in OpenCV)
    hue = int(scaled_x * 179)  # Adjust the multiplier as needed

    return intensity, saturation, hue

# Draw function to draw lines
def draw(img, corners, imgpts):
    corner = tuple(corners[0].ravel().astype("int32"))
    imgpts = imgpts.astype("int32")
    # Drawing lines to represent the cube from the chessboard corner
    img = cv.line(img, corner, tuple(imgpts[0].ravel()), (0,0,255), 3)
    img = cv.line(img, corner, tuple(imgpts[1].ravel()), (0,0,255), 3)
    img = cv.line(img, corner, tuple(imgpts[2].ravel()), (0,0,255), 3)
    return img

# draw cube
def draw_cube(img, corners, imgpts, bgr):
    imgpts = np.int32(imgpts).reshape(-1,2)
    # draw ground floor in green
    img = cv.drawContours(img, [imgpts[:4]],-1,(208,224,64),3)
    # draw pillars in blue color
    for i,j in zip(range(4),range(4,8)):
        img = cv.line(img, tuple(imgpts[i]), tuple(imgpts[j]),(208,224,64),3)
    # draw top layer in red color
    img = cv.drawContours(img, [imgpts[4:]],-1, bgr, -1)
    return img

# Axis and cube sizes
axis_size = 100
cube_size = 25
# create the axis points for the axes
axis_a = np.float32([[axis_size, 0, 0], [0, axis_size, 0], [0, 0, -axis_size]]).reshape(-1, 3)

# cube points
cube_points = np.float32([[0,0,0], [0,cube_size,0], [cube_size,cube_size,0], [cube_size,0,0],
                [0,0,-cube_size],[0,cube_size,-cube_size],[cube_size,cube_size,-cube_size],[cube_size,0,-cube_size] ]).reshape(-1, 3)

top_plane_center = np.float32([cube_size/2, cube_size/2, -cube_size])

top_plane_points = cube_points[4:]

for i in range(3):
    # Read the test image
    image = cv.imread("./final_photos/photo45_test.jpg")

    # Chessboard parameters
    CHESSBOARD_SIZE = (9, 6)
    SQUARE_SIZE = 25  # Size of each square in millimeters

    # Termination criteria for refining detected corners
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # Prepare object points (3D points in real world space)
    objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE

    

    # Convert to grayscale
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    # Find chessboard corners
    ret, corners = cv.findChessboardCorners(gray, CHESSBOARD_SIZE, 
                                            cv.CALIB_CB_ADAPTIVE_THRESH + 
                                            cv.CALIB_CB_FAST_CHECK + 
                                            cv.CALIB_CB_NORMALIZE_IMAGE)

    # Refine the corner positions
    corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


    # Solve for the rotation and translation vectors
    ret, rvec, tvec = cv.solvePnP(objp, corners2, mtx_list[i], dist_list[i])

    # Project the 3D axes points to 2D image points using the camera matrix and distortion coefficients
    image_points_3d, _ = cv.projectPoints(axis_a, rvec, tvec, mtx_list[i], dist_list[i])
    print(f"Run: {i}")
    print(f"Camera matrix: {mtx_list[i]}")
    height, width, _ = image.shape
    print(f"image resolution: {width, height}")

    # Draw the cube axes on the image
    img = draw(image, corners2, image_points_3d)

    # get hsv values
    v, s, h = hsv_calc(rvec, tvec, top_plane_center)
    bgr = hsvtobgr(h, s, v)

    img_points_3d_c, _ = cv.projectPoints(cube_points, rvec, tvec, mtx_list[i], dist_list[i])
    img = draw_cube(img, corners2, img_points_3d_c, bgr)

    # Show the image with the drawn cube axes
    cv.imshow('Cube on Image', img)
    cv.imwrite(f"./src/output_imgs/run_{i}.jpg", img)
    cv.waitKey(10000)
    cv.destroyAllWindows()

# CHOICE TASK 1, VIDEO CAPTURE:
video = cv.VideoCapture(0)
# Set resolutions before reading the video
frame_width = int(video.get(3)) 
frame_height = int(video.get(4)) 
size = (frame_width, frame_height) 

# output video file
result = cv.VideoWriter('choive_1_video.avi',  
                         cv.VideoWriter_fourcc(*'MJPG'), 
                         10, size)
while video.isOpened():


    ret_video, frame = video.read()

    if ret_video:
    # Chessboard parameters
        CHESSBOARD_SIZE = (9, 6)
        SQUARE_SIZE = 25  # Size of each square in millimeters

        # Termination criteria for refining detected corners
        criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        # Prepare object points (3D points in real world space)
        objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE

        

        # Convert to grayscale
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # Find chessboard corners
        ret, corners = cv.findChessboardCorners(gray, CHESSBOARD_SIZE, 
                                                cv.CALIB_CB_ADAPTIVE_THRESH + 
                                                cv.CALIB_CB_FAST_CHECK + 
                                                cv.CALIB_CB_NORMALIZE_IMAGE)

        # Refine the corner positions
        # corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        if ret:
            # Solve for the rotation and translation vectors
            ret, rvec, tvec = cv.solvePnP(objp, corners, mtx_list[0], dist_list[0])

            # Project the 3D axes points to 2D image points using the camera matrix and distortion coefficients
            image_points_3d, _ = cv.projectPoints(axis_a, rvec, tvec, mtx_list[0], dist_list[0])

            # Draw the cube axes on the image
            img = draw(frame, corners, image_points_3d)

            # get hsv values
            v, s, h = hsv_calc(rvec, tvec, top_plane_center)
            bgr = hsvtobgr(h, s, v)

            img_points_3d_c, _ = cv.projectPoints(cube_points, rvec, tvec, mtx_list[0], dist_list[0])
            img = draw_cube(img, corners, img_points_3d_c, bgr)

            # Show the image with the drawn cube axes
            result.write(img)
            cv.imshow('Cube on Image', img)

        if cv.waitKey(1) & 0xFF == ord('e'): # exit with 'e' key
            break

video.release()
result.release() 
cv.destroyAllWindows()
    