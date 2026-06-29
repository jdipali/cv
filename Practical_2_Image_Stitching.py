import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read two images
a = cv2.imread("C:/Users/Lenovo/image.jpg")
b = cv2.imread("C:/Users/Lenovo/download.jpg")

# Convert BGR to RGB for display
a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
b = cv2.cvtColor(b, cv2.COLOR_BGR2RGB)

# Resize b to match height of a (keep b's original width)
sa = a.shape  # (height, width, channels)
sb = b.shape
b = cv2.resize(b, (sb[1], sa[0]))  # resize to same height as a

# Stitch horizontally
c = np.hstack((a, b))

# Display
plt.figure(figsize=(12, 6))
plt.imshow(c)
plt.axis("off")
plt.title("Stitched Image")
plt.show()
