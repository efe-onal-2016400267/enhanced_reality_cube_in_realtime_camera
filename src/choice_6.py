import cv2 as cv
import numpy as np
import glob
import re
from mpl_toolkits import mplot3d
import numpy as np
import matplotlib.pyplot as plt

# Run 1: Use all 25 images.
all_images = glob.glob('./final_photos/*.jpg')
pattern = re.compile(r"^(?!.*test).*\.jpg") # all jpg's that do not contain 'test' in their name
all_25_images =  [f for f in all_images if pattern.search(f)]

# read the related parameters from the file
data = np.load("./camera_params/img_points_sep.npz")
dist = data["dist"]
mtx = data["mtx"]
img_points_sep = data["np_img_points_sep"]
fnames = data["images"]

cam_positions_from_chess = []
cam_orientations_from_chess = []

# Find the camera positions relative to the chessboard for choice task 6:
##### Choice task 6
# We have the calibrations.
# To get the position and orientation of the camera in the objpoints coordinate system,
# We need to: CamPos = R.T * ([0,0,0] - tvec) = R.T * (-tvec)
# We need the images, their corners to use in solvePnP, mtx, and dist of the calibration.
def camera_positions(images, mtx, dist, img_points_sep):
     # Chessboard parameters
    CHESSBOARD_SIZE = (9, 6)
    SQUARE_SIZE = 25  # Size of each square in millimeters

    # Prepare object points (3D points in real world space)
    objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE

    for i, fname in enumerate(images):
        img = cv.imread(fname)
        print(f"Image {fname} Points: {img_points_sep[i]}")
        ret, rvec, tvec = cv.solvePnP(objp, img_points_sep[i], mtx, dist)

        if ret:
            R, _ = cv.Rodrigues(rvec)

            # Inverse of the intrinsic matrix
            mtx_inv = np.linalg.inv(mtx)

            # Inverse of the rotation matrix
            R_inv = np.linalg.inv(R)

            # Compute the world coordinates
            x_im_hom = np.array([0, 0, 0, 1])  # Convert image coordinates to homogeneous
            cam_pos = R_inv @ mtx_inv @ x_im_hom[:3] - R_inv @ tvec.reshape(3, 1)
            cam_positions_from_chess.append(cam_pos.flatten())
            cam_orientations_from_chess.append(rvec.flatten())


    # Convert lists to numpy arrays
    camera_positions_array = np.array(cam_positions_from_chess)
    camera_orientations_array = np.array(cam_orientations_from_chess)
    
    fig = plt.figure()
 
    # syntax for 3-D projection
    ax = plt.axes(projection ='3d')
    X, Y = np.meshgrid(objp[:, 0],objp[:, 1])
    Z = np.zeros((len(objp[:, 0]),len(objp[:, 0])), np.float32)

    # TODO: find how to put the axes correctly.
    # plot the chessboard
    ax.plot_wireframe(X, Y, Z, color = 'green')
    # plot the axes:
    axis_length = 5.0


    # Plot the axes
    ax.plot3D([0.0, 20 * axis_length], [0.0, 0.0], [0.0, 0.0], color='red', linewidth=3)  # x-axis
    ax.plot3D([0.0, 0.0], [0.0, axis_length*20], [0.0, 0.0], color='red', linewidth=3)  # y-axis
    ax.plot3D([0.0, 0.0], [0.0, 0.0], [0.0, axis_length*20], color='red', linewidth=3)  # z-axis


    for i in range(len(camera_positions_array)):
        pos = camera_positions_array[i]
        rvec = camera_orientations_array[i]

        # Use the rotation vector to create the rotation matrix
        R, _ = cv.Rodrigues(rvec)

        # Create a vector in the direction of the camera's orientation (forward vector)
        forward_vector = np.array([0, 0, -1])  # The camera is typically facing the negative Z direction

        # Transform the forward vector using the rotation matrix
        camera_direction = R.dot(forward_vector)

        # Plot the camera position as a blue dot
        ax.scatter(pos[0], pos[1], pos[2], c="blue", s=50)
        print(f"{fnames[i].split('/', -1)[2]}: {pos[0], pos[1], pos[2]}")
        ax.text(pos[0], pos[1], pos[2], fnames[i].split("/", -1)[2])

        # Create the arrow head and tail for orientation
        ax.plot3D([pos[0], pos[0] + camera_direction[0] * axis_length*10],
                  [pos[1], pos[1] + camera_direction[1] * axis_length*10],
                  [pos[2], pos[2] + camera_direction[2] * axis_length*10], color="blue", linewidth=2)

    plt.show()



# Call the function to compute camera positions
camera_positions(fnames, mtx, dist, img_points_sep)
