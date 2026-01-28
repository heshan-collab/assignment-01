import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

img = cv.imread('C:/Users/chand/Downloads/runway.png', cv.IMREAD_GRAYSCALE)

gamma_val_a = 0.5
t_gamma_a = np.array([(i / 255.0) ** gamma_val_a * 255
for i in np.arange(0, 256)]).astype(np.uint8).reshape(1, 256)
img_gamma_a = cv.LUT(img, t_gamma_a)

plt.imshow(img_gamma_a, cmap='gray')
plt.title("Gamma=0.5")
plt.axis('off')
plt.show()