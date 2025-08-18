# Script just to see what the fire outlines look like, is it segmentation or boxes?
import cv2
import os
import numpy as np

# Path to ground truths folder
mask_folder = r"U:\Dissertation\Data\FLAME\Masks"

# Get one image filename from directory
mask_files = [f for f in os.listdir(mask_folder) if f.endswith((".png", ".jpg", ".bmp", ".tif"))]
if not mask_files:
    raise FileNotFoundError("No image files found in the directory.")

# Load the first mask
mask_path = os.path.join(mask_folder, mask_files[0])
mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

# Convert 1 -> 255
mask_display = np.where(mask == 1, 255, 0).astype(np.uint8)

# Show the image
cv2.imshow("Ground Truth Mask", mask_display)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Conclusion: They are segmented, and there are no boxes.