import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

img = cv.imread('C:/Users/chand/Downloads/runway.png', cv.IMREAD_GRAYSCALE)

gamma_val_b = 2.0
t_gamma_b = np.array([(i / 255.0) ** gamma_val_b * 255
for i in np.arange(0, 256)]).astype(np.uint8).reshape(1, 256)
img_gamma_b = cv.LUT(img, t_gamma_b)

plt.imshow(img_gamma_b, cmap='gray')
plt.title("Gamma=2.0")
plt.axis('off')
plt.show()