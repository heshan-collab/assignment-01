import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Load image
img = cv2.imread('C:/Users/chand/Downloads/taylor.jpg')

if img is None:
    print("Image not found")
    exit()

# 2. Convert to float for precision
img_float = img.astype(np.float32)

# 3. Apply Gaussian Blur
blurred = cv2.GaussianBlur(img_float, (5, 5), 1.0)

# 4. Create mask (detail extraction)
mask = img_float - blurred

# 5. Add mask back to original (sharpening)
alpha = 1.5   # sharpening strength
sharpened_unsharp = img_float + alpha * mask

# 6. Clip values and convert back to uint8
sharpened_unsharp = np.clip(sharpened_unsharp, 0, 255).astype(np.uint8)

# -------- DISPLAY RESULTS --------
plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(blurred.astype(np.uint8), cv2.COLOR_BGR2RGB))
plt.title("Blurred Image")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(sharpened_unsharp, cv2.COLOR_BGR2RGB))
plt.title("Sharpened (Unsharp Masking)")
plt.axis('off')

plt.tight_layout()
plt.show()
