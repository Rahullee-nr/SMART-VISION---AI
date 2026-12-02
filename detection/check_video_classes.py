
import cv2
from ultralytics import YOLO
from collections import Counter

model = YOLO("yolo26n.pt")

cap = cv2.VideoCapture("data/videos/mixed_traffic.mp4")

object_counts = Counter()

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=0.5, verbose=False)

    for box in results[0].boxes:

        class_id = int(box.cls[0])
        object_name = results[0].names[class_id]

        object_counts[object_name] += 1

cap.release()

print("\n===== SMARTVISION AI OBJECT SUMMARY =====")

for obj, count in object_counts.items():
    print(f"{obj}: {count}")

print("========================================")
