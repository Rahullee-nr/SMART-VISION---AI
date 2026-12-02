
import cv2
import csv
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo26n.pt")

# Open CCTV video
cap = cv2.VideoCapture("data/videos/solutions_ci_demo.mp4")

if not cap.isOpened():
    print("Cannot open video")
    exit()

# Create CSV file
csv_file = open("detections.csv", "w", newline="")

writer = csv.writer(csv_file)

# Write column headings
writer.writerow([
    "Frame",
    "Timestamp",
    "Object",
    "Confidence"
])

frame_number = 0

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    video_time = frame_number / fps if fps > 0 else 0

    # Detect objects
    results = model(frame, conf=0.5)

    # Extract information
    for box in results[0].boxes:

        class_id = int(box.cls[0])
        object_name = results[0].names[class_id]
        confidence = float(box.conf[0])

        confidence_percent = round(confidence * 100, 2)

        # Save to CSV
        writer.writerow([
            frame_number,
            round(video_time, 2),
            object_name,
            confidence_percent
        ])

        print(object_name, confidence_percent)

    # Display video
    annotated_frame = results[0].plot()

    cv2.imshow("SmartVision AI", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
csv_file.close()
cv2.destroyAllWindows()

print("Detection data saved successfully!")
