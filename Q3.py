import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

def equalize_hist_manual(img):
    # 1. Calculate the histogram
    hist, _ = np.histogram(img.flatten(), 256, [0, 256])
    # 2. Calculate the CDF
    cdf = hist.cumsum()
    # 3. Normalize CDF (0-255)
    # Formula: (L-1) * CDF / Total_Pixels
    cdf_normalized = (cdf * 255 / cdf.max()).astype('uint8')
    # 4. Map the original pixels to new values with normalized CDF
    # g = t[f]
    return cdf_normalized[img]

# Load grayscale image
img = cv.imread('C:/Users/chand/Downloads/runway.png', 0)

# Apply function
new_img = equalize_hist_manual(img)

#Display
plt.figure(figsize=(10, 5))
plt.subplot(121), plt.imshow(img, cmap='gray'), plt.title('Original')
plt.subplot(122), plt.imshow(new_img, cmap='gray'), plt.title('Equalized')
plt.show()