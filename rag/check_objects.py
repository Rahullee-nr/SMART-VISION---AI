
import firebase_admin
from firebase_admin import credentials, firestore
from collections import Counter

# Connect Firebase
cred = credentials.Certificate(
    "cloud/serviceAccountKey.json"
)

firebase_admin.initialize_app(cred)

db = firestore.client()

# Retrieve records
docs = db.collection("detections").stream()

object_counts = Counter()

for doc in docs:

    data = doc.to_dict()

    # Only count new video records
    if data.get("camera_id") == "CAM002":

        object_name = data.get("object", "unknown")

        object_counts[object_name] += 1

print("\n--- CAM002 Detection Summary ---")

for obj, count in object_counts.items():
    print(obj, ":", count)

print("Total CAM002 records:", sum(object_counts.values()))
