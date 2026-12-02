
import cv2

# Connect to the default webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not detected!")
else:
    print("Webcam connected successfully!")
    
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Unable to read webcam")
            break

        cv2.imshow("SmartVision AI - Live Camera", frame)

        # Press Q to close the camera
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
