import cv2
import numpy as np
import matplotlib.pyplot as plt

def bilateral_filter_manual_method2(image, d, sigma_s, sigma_r):
    h, w = image.shape
    radius = d // 2

    image = image.astype(np.float32)

    padded = cv2.copyMakeBorder(
        image, radius, radius, radius, radius, cv2.BORDER_REFLECT
    )

    output = np.zeros((h, w), dtype=np.float32)

    x, y = np.meshgrid(
        np.arange(-radius, radius + 1),
        np.arange(-radius, radius + 1)
    )
    spatial_kernel = np.exp(-(x**2 + y**2) / (2 * sigma_s**2))

    for i in range(h):
        for j in range(w):
            window = padded[i:i + d, j:j + d]
            center = padded[i + radius, j + radius]

            range_kernel = np.exp(
                -((window - center) ** 2) / (2 * sigma_r**2)
            )

            weights = spatial_kernel * range_kernel
            output[i, j] = np.sum(weights * window) / np.sum(weights)

    return output.astype(np.uint8)


# ---------------- MAIN ----------------
img = cv2.imread('C:/Users/chand/Downloads/highlights_and_shadows.jpg', 0)

if img is None:
    print("Image not found")
    exit()

# Parameters
d = 9
sigma_s = 75
sigma_r = 75

# Filters
gaussian = cv2.GaussianBlur(img, (d, d), sigma_s)
bilateral_cv = cv2.bilateralFilter(img, d, sigma_r, sigma_s)
bilateral_manual2 = bilateral_filter_manual_method2(img, d, sigma_s, sigma_r)

# -------- DISPLAY RESULTS --------
plt.figure(figsize=(12, 10))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(gaussian, cmap='gray')
plt.title("Gaussian Blur")
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(bilateral_cv, cmap='gray')
plt.title("OpenCV Bilateral Filter")
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(bilateral_manual2, cmap='gray')
plt.title("Manual Bilateral Filter (Method 2)")
plt.axis('off')

plt.tight_layout()
plt.show()

# -------- DIFFERENCE DISPLAY --------
diff = np.abs(bilateral_cv.astype(np.float32) - bilateral_manual2.astype(np.float32))

plt.figure(figsize=(5,5))
plt.imshow(diff, cmap='hot')
plt.title("Difference Image (OpenCV vs Manual)")
plt.colorbar()
plt.axis('off')
plt.show()

print(f"Average Difference: {np.mean(diff):.4f}")
