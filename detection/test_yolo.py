
from ultralytics import YOLO

# 1. Load the pretrained YOLO model
model = YOLO("yolo26n.pt")

# 2. Give an image as input
results = model.predict(
    source="data/images/bus.jpg",
    save=True,
    conf=0.5
)

# 3. Display detected objects
for result in results:

    for box in result.boxes:

        class_id = int(box.cls[0])

        object_name = result.names[class_id]

        confidence = float(box.conf[0])

        print("Object:", object_name)
        # print("Confidence:", round(confidence, 2))
        print("Confidence percentage:", round(confidence * 100, 2), "%")
        print("----------------")
        
print("Detection completed!")
