
import cv2
import firebase_admin
from firebase_admin import credentials, firestore
from ultralytics import YOLO
from datetime import datetime

# 1. Connect Firebase
cred = credentials.Certificate(
    "cloud/serviceAccountKey.json"
)

firebase_admin.initialize_app(cred)
db = firestore.client()

print("Firebase connected!")

# 2. Load YOLO model
model = YOLO("yolo26n.pt")

# 3. Open CCTV video
cap = cv2.VideoCapture(
    "data/videos/mixed_traffic.mp4"
)

if not cap.isOpened():
    print("Cannot open video")
    exit()

frame_number = 0

# 4. Process video
while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    video_time = frame_number / fps if fps > 0 else 0

    # 5. Detect objects
    results = model(frame, conf=0.5)

    # 6. Extract and save information
    for box in results[0].boxes:

        class_id = int(box.cls[0])
        object_name = results[0].names[class_id]
        confidence = float(box.conf[0])

        snapshot_name = None
        snapshot_path = None

        # Save snapshot when a person is detected
        if object_name == "person":

            snapshot_name = f"person_frame_{frame_number}.jpg"

            snapshot_path = f"data/snapshots/{snapshot_name}"

            cv2.imwrite(snapshot_path, frame)

            print("Snapshot saved:", snapshot_path)

        detection_data = {
            "camera_id": "CAM002",
            "object": object_name,
            "confidence": round(confidence * 100, 2),
            "frame_number": frame_number,
            "video_timestamp": round(video_time, 2),
            "created_at": datetime.now().isoformat(),
            "snapshot_name": snapshot_name,
            "snapshot_path": snapshot_path
        }

        db.collection("detections").add(detection_data)

        print("Saved:", object_name, round(confidence * 100, 2), "%")

    # 7. Display video
    annotated_frame = results[0].plot()

    cv2.imshow("SmartVision AI", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("YOLO detection data uploaded to Firebase!")
