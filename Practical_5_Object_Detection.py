from ultralytics import YOLO
import cv2
from IPython.display import display
from PIL import Image

MODEL = "yolov8x.pt"
model = YOLO(MODEL)

results = model("E:/Sem 2/CV/image.jpg")

for r in results:
    im_array = r.plot()
    im = cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB)
    pil_im = Image.fromarray(im)
    display(pil_im)
