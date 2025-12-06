import cv2
import numpy as np

# Load the input image
image_path = input("Enter image path: ")  # You can replace this with a specific path like "image.jpg"
img = cv2.imread(image_path)

# Check if the image exists
if img is None:
    print("Error: Image not found!")
    exit()

# Show original image
cv2.imshow("Original Image", img)

# 1. Convert the image to Grayscale
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow("Grayscale Image", gray_img)
cv2.imwrite('grayscale_image.jpg', gray_img)

# 2. Apply Gaussian Blur
blurred_img = cv2.GaussianBlur(img, (15, 15), 0)
cv2.imshow("Gaussian Blurred Image", blurred_img)
cv2.imwrite('blurred_image.jpg', blurred_img)

# 3. Edge Detection using Canny
edges_img = cv2.Canny(img, 100, 200)
cv2.imshow("Edge Detection (Canny)", edges_img)
cv2.imwrite('edges_image.jpg', edges_img)

# 4. Apply Thresholding (Binary Inverse Threshold)
_, threshold_img = cv2.threshold(gray_img, 127, 255, cv2.THRESH_BINARY_INV)
cv2.imshow("Thresholded Image", threshold_img)
cv2.imwrite('threshold_image.jpg', threshold_img)

# 5. Apply Morphological Operations (Erosion & Dilation)
kernel = np.ones((5, 5), np.uint8)

# Erosion
erosion_img = cv2.erode(gray_img, kernel, iterations=1)
cv2.imshow("Erosion Image", erosion_img)
cv2.imwrite('erosion_image.jpg', erosion_img)

# Dilation
dilation_img = cv2.dilate(gray_img, kernel, iterations=1)
cv2.imshow("Dilation Image", dilation_img)
cv2.imwrite('dilation_image.jpg', dilation_img)

# 6. Apply Opening (Erosion followed by Dilation)
opening_img = cv2.morphologyEx(gray_img, cv2.MORPH_OPEN, kernel)
cv2.imshow("Opening (Erosion + Dilation)", opening_img)
cv2.imwrite('opening_image.jpg', opening_img)

# 7. Apply Closing (Dilation followed by Erosion)
closing_img = cv2.morphologyEx(gray_img, cv2.MORPH_CLOSE, kernel)
cv2.imshow("Closing (Dilation + Erosion)", closing_img)
cv2.imwrite('closing_image.jpg', closing_img)

# Wait until a key is pressed to close windows
cv2.waitKey(0)
cv2.destroyAllWindows()
