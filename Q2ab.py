import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

img_bgr = cv.imread('C:/Users/chand/Downloads/highlights_and_shadows.jpg')

img_lab = cv.cvtColor(img_bgr, cv.COLOR_BGR2Lab)
l_channel, a_channel, b_channel = cv.split(img_lab)
gamma = 3.0
lut = np.array([((i / 255.0) ** gamma) * 255
for i in np.arange(0, 256)]).astype(np.uint8).reshape(1, 256)
l_corrected = cv.LUT(l_channel, lut)
merged_lab = cv.merge((l_corrected, a_channel, b_channel))
img_corrected = cv.cvtColor(merged_lab, cv.COLOR_Lab2BGR)

plt.figure(figsize=(14, 8))
plt.subplot(2, 2, 1)

plt.imshow(cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(cv.cvtColor(img_corrected, cv.COLOR_BGR2RGB))
plt.title(f"Corrected Image (Gamma = {gamma})")
plt.axis('off')

plt.subplot(2, 2, 3)
plt.hist(l_channel.ravel(), 256, [0, 256], color='gray', alpha=0.7)
plt.title("Histogram: Original L Channel")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.subplot(2, 2, 4)
plt.hist(l_corrected.ravel(), 256, [0, 256], color='gray', alpha=0.7)
plt.title(f"Histogram: Corrected L Channel (Gamma = {gamma})")
plt.xlabel("Pixel Intensity")

plt.tight_layout()
plt.show()