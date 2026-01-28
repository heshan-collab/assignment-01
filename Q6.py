import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# -------------------------------
# Load image (grayscale)
# -------------------------------
img = cv2.imread('C:/Users/chand/Downloads/looking_out.jpg', 0)

if img is None:
    print("Image not found")
    exit()

# =========================================================
# (b) Normalized 5×5 Derivative-of-Gaussian Kernels (σ = 2)
# =========================================================

sigma = 2
size = 5
k = size // 2

x = np.arange(-k, k+1)
y = np.arange(-k, k+1)
X, Y = np.meshgrid(x, y)

# Gaussian
G = (1/(2*np.pi*sigma**2)) * np.exp(-(X**2 + Y**2)/(2*sigma**2))

# Derivatives of Gaussian
Gx = -(X/(sigma**2)) * G
Gy = -(Y/(sigma**2)) * G

# Normalize kernels
Gx = Gx / np.sum(np.abs(Gx))
Gy = Gy / np.sum(np.abs(Gy))

print("5x5 DoG Kernel (X-direction):\n", Gx)
print("\n5x5 DoG Kernel (Y-direction):\n", Gy)

# =========================================================
# (c) 51×51 DoG Kernel 3D Visualization
# =========================================================

size3d = 51
k3d = size3d // 2
x3 = np.arange(-k3d, k3d+1)
y3 = np.arange(-k3d, k3d+1)
X3, Y3 = np.meshgrid(x3, y3)

G3 = (1/(2*np.pi*sigma**2)) * np.exp(-(X3**2 + Y3**2)/(2*sigma**2))
Gx3 = -(X3/(sigma**2)) * G3   # derivative in x direction

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X3, Y3, Gx3, cmap='viridis')
ax.set_title("3D Surface Plot of 51×51 DoG Kernel (X-direction)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Kernel Value")
plt.show()

# =========================================================
# (d) Apply DoG kernels → Image Gradients
# =========================================================

grad_x_dog = cv2.filter2D(img.astype(np.float32), -1, Gx)
grad_y_dog = cv2.filter2D(img.astype(np.float32), -1, Gy)

magnitude_dog = np.sqrt(grad_x_dog**2 + grad_y_dog**2)

# =========================================================
# (e) Sobel Gradients (OpenCV)
# =========================================================

sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)

# =========================================================
# DISPLAY RESULTS
# =========================================================

plt.figure(figsize=(14, 10))

plt.subplot(3, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Original")
plt.axis('off')

plt.subplot(3, 3, 2)
plt.imshow(grad_x_dog, cmap='gray')
plt.title("DoG Gradient X")
plt.axis('off')

plt.subplot(3, 3, 3)
plt.imshow(grad_y_dog, cmap='gray')
plt.title("DoG Gradient Y")
plt.axis('off')

plt.subplot(3, 3, 4)
plt.imshow(magnitude_dog, cmap='gray')
plt.title("DoG Gradient Magnitude")
plt.axis('off')

plt.subplot(3, 3, 5)
plt.imshow(sobel_x, cmap='gray')
plt.title("Sobel X")
plt.axis('off')

plt.subplot(3, 3, 6)
plt.imshow(sobel_y, cmap='gray')
plt.title("Sobel Y")
plt.axis('off')

plt.subplot(3, 3, 7)
plt.imshow(sobel_mag, cmap='gray')
plt.title("Sobel Magnitude")
plt.axis('off')

plt.tight_layout()
plt.show()
