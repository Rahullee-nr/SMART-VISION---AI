
import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo26n.pt")

# Open CCTV video
cap = cv2.VideoCapture("data/videos/mixed_traffic.mp4")

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

# Get video information
fps = cap.get(cv2.CAP_PROP_FPS)
frame_number = 0

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    # Calculate video timestamp
    video_time = frame_number / fps

    # Detect objects
    results = model(frame, conf=0.5)
    if frame_number <= 10:
        print("Frame:", frame_number)
        print("Detected objects:", len(results[0].boxes))
    # print("Frame:", frame_number)
    # print("Detected objects:", len(results[0].boxes))

    # Extract object information
    for box in results[0].boxes:

        class_id = int(box.cls[0])
        object_name = results[0].names[class_id]
        confidence = float(box.conf[0])

        print("Frame:", frame_number)
        print("Video time:", round(video_time, 2), "seconds")
        print("Object:", object_name)
        print("Confidence:", round(confidence * 100, 2), "%")
        print("------------------------")

    # Display detection
    annotated_frame = results[0].plot()

    cv2.imshow("SmartVision AI Surveillance", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Detection and information extraction completed!")
