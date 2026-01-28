import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

img = cv.imread('C:/Users/chand/Downloads/runway.png', cv.IMREAD_GRAYSCALE)

r1 = int(0.2 * 255)
r2 = int(0.8 * 255)
t1 = np.zeros(r1, dtype=np.uint8)
t2 = np.linspace(0, 255, r2 - r1 + 1).astype(np.uint8)
t3 = np.full(256 - len(t1) - len(t2), 255, dtype=np.uint8)
transform_table = np.concatenate((t1, t2, t3), axis=0).astype(np.uint8).reshape(1, 256)
img_contrast = cv.LUT(img, transform_table)

plt.imshow(img_contrast, cmap='gray')
plt.title("Contrast Stretching")
plt.axis('off')
plt.show()