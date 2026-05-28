import cv2 as cv
"""
img = cv.imread("./final_photos/photo2_man.jpg")
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
cv.imshow("gray", gray)
cv.waitKey(1000)
clahe = cv.createCLAHE(clipLimit=20.0, tileGridSize=(8,8))
gray = clahe.apply(gray)
cv.imshow("gray", gray)
cv.waitKey(1000)
"""

import numpy as np
# Load grayscale image
img = cv.imread("./final_photos/photo49_man.jpg", cv.IMREAD_GRAYSCALE)
clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
img = clahe.apply(img)

# Apply Sobel filter to detect edges in X and Y directions
grad_x = cv.Sobel(img, cv.CV_64F, 1, 0, ksize=3)
grad_y = cv.Sobel(img, cv.CV_64F, 0, 1, ksize=3)

# Combine gradients to get the overall edge magnitude
magnitude = cv.magnitude(grad_x, grad_y)

# Thresholding to highlight high-contrast regions
_, contrast_points = cv.threshold(magnitude, 50, 255, cv.THRESH_BINARY)

# Show the result
cv.imshow("High Contrast Regions", contrast_points)
cv.waitKey(0)
cv.destroyAllWindows()
