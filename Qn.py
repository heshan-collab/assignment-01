import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Required for 3D plotting

def get_gaussian_kernel(k_size, sigma):
    """
    Generates a normalized 2D Gaussian kernel
    """
    center = k_size // 2
    x, y = np.mgrid[-center:center+1, -center:center+1]

    kernel = (1 / (2 * np.pi * sigma**2)) * \
             np.exp(-(x**2 + y**2) / (2 * sigma**2))

    kernel = kernel / kernel.sum()  # Normalize
    return kernel


# ---------------- Part (a): 5x5 Gaussian Kernel ----------------
sigma = 2
kernel_5x5 = get_gaussian_kernel(5, sigma)

print("--- Part (a): Normalized 5x5 Gaussian Kernel (Sigma=2) ---")
np.set_printoptions(precision=4, suppress=True)
print(kernel_5x5)


# ---------------- Part (b): 3D Visualization ----------------
k_size_large = 51
kernel_large = get_gaussian_kernel(k_size_large, sigma)

center = k_size_large // 2
X, Y = np.meshgrid(
    np.arange(-center, center + 1),
    np.arange(-center, center + 1)
)

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(
    X, Y, kernel_large,
    cmap='viridis',
    edgecolor='none'
)

ax.set_title("3D Gaussian Kernel (51x51, σ = 2)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Kernel Value")

fig.colorbar(surf, shrink=0.5, aspect=10)
plt.show()
