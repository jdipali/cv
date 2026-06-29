import torch
from PIL import Image
import matplotlib.pyplot as plt

model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)

image = r"C:/Users/Lenovo/pedestrian.jpg"
results = model(image)
results.print()
results.show()
