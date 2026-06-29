import cv2
import matplotlib.pyplot as plt

I = cv2.imread("C:/Users/Lenovo/group.jpg")
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

gray = cv2.cvtColor(I, cv2.COLOR_RGB2GRAY)

BB = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

for x, y, w, h in BB:
    cv2.rectangle(I, (x, y), (x + w, y + h), (255, 0, 0), 3)

plt.figure(figsize=(8, 6))
plt.imshow(I)
plt.title("Face Detection")
plt.axis("off")
plt.show()

print(f"Total faces detected: {len(BB)}")
