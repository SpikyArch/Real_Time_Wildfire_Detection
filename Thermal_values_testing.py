
import tifffile as tiff
import numpy as np
import matplotlib.pyplot as plt
import cv2

# Load the TIFF
img = tiff.imread("U:/Dissertation/Data/Radiometric_values/00001.TIFF")

# Show as a temperature map
plt.imshow(img, cmap="inferno")
plt.colorbar(label="Temperature (°C)")
plt.title("Radiometric Thermal Image")
plt.show()

# Example: access pixel temperature at row 100, col 200
print("Pixel temperature:", img[100, 200], "°C")

max_temp = img.max()
print(f"Maximum temperature in image: {max_temp:.2f} °C")

# 2. Define threshold (e.g. 400 °C)
threshold = 250

# 3. Create mask
mask = img >= threshold

# 4. Apply mask (set values below threshold to NaN so they won't show in plot)
masked_img = np.where(mask, img, np.nan)

# 5. Plot masked image
plt.imshow(masked_img, cmap="inferno")
plt.colorbar(label="Temperature (°C)")
plt.title(f"Pixels above {threshold} °C (max = {max_temp:.2f} °C)")
plt.show()

# 6. Morphological operations (Erosion + Dilation)
kernel = np.ones((7, 7), np.uint8)  # you can change (3,3) to (5,5) for stronger effect
eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
opened = cv2.dilate(eroded, kernel, iterations=1)

# 7. Apply cleaned mask to the image
cleaned_img = np.where(opened.astype(bool), img, np.nan)

# 8. Show result
plt.imshow(cleaned_img, cmap="inferno")
plt.colorbar(label="Temperature (°C)")
plt.title(f"Cleaned Pixels above {threshold} °C")
plt.show()