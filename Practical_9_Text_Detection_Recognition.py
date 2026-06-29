# Practical No. 9 - Text Detection and Recognition (Python / Jupyter)

import cv2
import pytesseract as pytesseract
import matplotlib.pyplot as plt

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

image = cv2.imread("C:/Users/Lenovo/text-image.jpg")
height, width, c = image.shape

words = pytesseract.image_to_string(image)
print(words)

letter_boxes = pytesseract.image_to_boxes(image)
for box in letter_boxes.splitlines():
    box = box.split()
    x, y, w, h = int(box[1]), int(box[2]), int(box[3]), int(box[4])
    cv2.rectangle(image, (x, height - y), (w, height - h), (0, 0, 255), 3)
    cv2.putText(
        image, box[0], (x, height - h + 50), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 0, 255), 2
    )

plt.imshow(image)
plt.axis("off")
plt.show()
