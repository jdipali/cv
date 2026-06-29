import cv2
import matplotlib.pyplot as plt

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

video = cv2.VideoCapture("C:/Users/Lenovo/face.mp4")

ret, videoFrame = video.read()

if not ret:
    print("Error: Could not read video file. Check the path.")
else:
    videoFrame_rgb = cv2.cvtColor(videoFrame, cv2.COLOR_BGR2RGB)

    gray = cv2.cvtColor(videoFrame, cv2.COLOR_BGR2GRAY)

    bbox = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for x, y, w, h in bbox:
        cv2.rectangle(videoFrame_rgb, (x, y), (x + w, y + h), (255, 0, 0), 3)
        cv2.putText(
            videoFrame_rgb,
            "Face",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 0, 0),
            2,
        )

    plt.figure(figsize=(8, 6))
    plt.imshow(videoFrame_rgb)
    plt.title("Detected Face")
    plt.axis("off")
    plt.show()

    print(f"Total faces detected: {len(bbox)}")

video.release()
