import cv2
import matplotlib.pyplot as plt
import numpy as np

# ---------- Load foreground image ----------
I = cv2.imread("C:/Users/Lenovo/bimage.jpg")
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB) / 255
plt.imshow(I), plt.axis("off")
plt.show()

# ---------- Load alpha (grayscale) ----------
alpha_ex = cv2.imread("C:/Users/Lenovo/bimage.jpg", cv2.IMREAD_GRAYSCALE) / 255
plt.imshow(alpha_ex, cmap="gray"), plt.axis("off")
plt.show()

# ---------- Composite over green background ----------
n_rows = I.shape[0]
n_cols = I.shape[1]
n_pixels = n_rows * n_cols

I = np.reshape(I, (n_pixels, 3))
I[:, 0] = I[:, 1]
I[:, 2] = I[:, 1]

alpha_ex = np.reshape(alpha_ex, (n_pixels, 1))
G_B = 1
I = alpha_ex * I + (1 - alpha_ex) * [0, G_B, 0]
I = np.reshape(I, (n_rows, n_cols, 3))
plt.imshow(I), plt.axis("off")
plt.show()

# ---------- Recover alpha ----------
R_I = I[:, :, 0]
G_I = I[:, :, 1]
B_I = I[:, :, 2]
alpha = (R_I - (G_I - G_B)) / G_B
plt.imshow(alpha, cmap="gray"), plt.axis("off")
plt.show()

alpha = np.reshape(alpha, (n_pixels, 1))
error = np.linalg.norm(alpha - alpha_ex) / np.linalg.norm(alpha_ex)
print(f"Error (alpha): {error:.2e}")

# ---------- Composite onto new background ----------
K = cv2.imread("C:/Users/Lenovo/background.jpg")
K = cv2.cvtColor(K, cv2.COLOR_BGR2RGB) / 255
K = K[:n_rows, :n_cols, :]
plt.imshow(K), plt.axis("off")
plt.show()

K = np.reshape(K, (n_pixels, 3))
R_I = np.reshape(R_I, (n_pixels, 1))
J = np.tile(R_I, 3) + (1 - alpha) * K
J = np.reshape(J, (n_rows, n_cols, 3))
plt.imshow(J), plt.axis("off")
plt.show()
