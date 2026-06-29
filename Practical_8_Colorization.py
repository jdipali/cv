import cv2
import numpy as np
import matplotlib.pyplot as plt

# ---------- Grayscale image ----------
img = cv2.imread("C:/Users/Lenovo/rose.jpg", 0)
plt.figure(figsize=(6, 4))
plt.title("Grayscale Image")
plt.imshow(img, cmap="gray")
plt.axis("off")
plt.show()

# ---------- Colorized image ----------
colorized = cv2.applyColorMap(img, cv2.COLORMAP_JET)
cv2.imwrite("C:/Users/Lenovo/colorized_image.png", colorized)
plt.figure(figsize=(6, 4))
plt.title("Colorized Image")
plt.imshow(colorized)
plt.axis("off")
plt.show()

cv2.destroyAllWindows()

# ---------- Merge images ----------
img1 = cv2.imread("C:/Users/Lenovo/rose.jpg")
img2 = cv2.imread("C:/Users/Lenovo/colorized_image.png")

merged_horizontal = np.hstack((img1, img2))
merged_vertical = np.vstack((img1, img2))

plt.figure(figsize=(12, 4))
plt.title("Horizontal Merge")
plt.imshow(merged_horizontal)
plt.axis("off")
plt.show()

plt.figure(figsize=(6, 8))
plt.title("Vertical Merge")
plt.imshow(merged_vertical)
plt.axis("off")
plt.show()
