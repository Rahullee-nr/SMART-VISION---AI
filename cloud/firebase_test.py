
import firebase_admin
from firebase_admin import credentials, firestore

# Load Firebase service account
cred = credentials.Certificate(
    "cloud/serviceAccountKey.json"
)

# Initialize Firebase
firebase_admin.initialize_app(cred)

# Connect to Firestore
db = firestore.client()

# Test data
data = {
    "object": "person",
    "confidence": 95.5,
    "timestamp": "00:02:07",
    "camera_id": "CAM001"
}

# Save data to Firestore
db.collection("detections").add(data)

print("Firebase connected successfully!")
print("Test detection saved!")
