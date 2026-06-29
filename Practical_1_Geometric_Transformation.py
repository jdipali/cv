import cv2
import numpy as np
import matplotlib.pyplot as plt

IMAGE_PATH = "C:/Users/Lenovo/image.jpg"

# -------------------------------------------------------
# 1. Rotation
# -------------------------------------------------------
I = cv2.imread(IMAGE_PATH)
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)

h, w = I.shape[:2]
center = (w // 2, h // 2)
matrix = cv2.getRotationMatrix2D(center, 35, 1.0)
J = cv2.warpAffine(I, matrix, (w, h), flags=cv2.INTER_LINEAR)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow(I)
plt.title("Original Image")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(J)
plt.title("Rotated Image (35°)")
plt.axis("off")
plt.suptitle("Rotation")
plt.tight_layout()
plt.show()

# -------------------------------------------------------
# 2. Translation
# -------------------------------------------------------
I = cv2.imread(IMAGE_PATH)
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)

shiftX = 50
shiftY = 50
h, w, c = I.shape
n1 = np.zeros((h + shiftY, w + shiftX, c), dtype=np.uint8)
n1[shiftY : shiftY + h, shiftX : shiftX + w] = I

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow(I)
plt.title("Original Image")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(n1)
plt.title("Translated Image")
plt.axis("off")
plt.suptitle("Translation")
plt.tight_layout()
plt.show()

# -------------------------------------------------------
# 3. Scaling
# -------------------------------------------------------
I = cv2.imread(IMAGE_PATH)
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)

J = cv2.resize(I, (0, 0), fx=0.5, fy=0.5)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow(I)
plt.title(f"Original Image {I.shape[1]}x{I.shape[0]}")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(J)
plt.title(f"Scaled Image {J.shape[1]}x{J.shape[0]}")
plt.axis("off")
plt.suptitle("Scaling (0.5x)")
plt.tight_layout()
plt.show()

# -------------------------------------------------------
# 4. Reflection (Horizontal Flip)
# -------------------------------------------------------
I = cv2.imread(IMAGE_PATH)
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)

J = cv2.flip(I, 1)  # 1 = horizontal flip (same as flipdim along axis 2 in MATLAB)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow(I)
plt.title("Original Image")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(J)
plt.title("Reflected Image")
plt.axis("off")
plt.suptitle("Reflection")
plt.tight_layout()
plt.show()
