import pickle
import faiss
import numpy as np
import firebase_admin
from firebase_admin import credentials, firestore
from sentence_transformers import SentenceTransformer

# 1. Connect Firebase
cred = credentials.Certificate("cloud/serviceAccountKey.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

print("Firebase connected!")

# 2. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded!")

# 3. Retrieve CAM002 records
docs = db.collection("detections").where(
    "camera_id", "==", "CAM002"
).stream()

documents = []
object_names = []

# 4. Convert Firebase records into text
for doc in docs:
    data = doc.to_dict()

    object_name = data.get("object", "unknown")

    text = (
        f"A {object_name} was detected "
        f"by camera {data.get('camera_id')}. "
        f"Confidence was {data.get('confidence', 0)} percent."
    )

    documents.append(text)
    object_names.append(object_name)

print("Total documents:", len(documents))
print("\nAvailable object categories:")
print(set(object_names))


# 5. Generate embeddings and create FAISS index
if len(documents) > 0:

    embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    vectors = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(384)
    index.add(vectors)
    # Save FAISS index permanently
    faiss.write_index(index, "rag_index/smartvision.index")
    # Save detection metadata
    metadata = {
    "documents": documents,
    "object_names": object_names
}

    with open("rag_index/metadata.pkl", "wb") as file:
        pickle.dump(metadata, file)

    print("Metadata saved successfully!")

    print("FAISS index saved successfully!")

    print("\nFAISS index created successfully!")
    print("Total vectors stored:", index.ntotal)
    print("Vector dimensions:", vectors.shape[1])

    # 6. Get user query
    query = input("\nAsk SmartVision AI: ").lower()

    # 7. Identify requested object category
    if "two wheeler" in query or "two-wheeler" in query:
        target = ["motorcycle", "bicycle"]

    elif "four wheeler" in query or "four-wheeler" in query:
        target = ["car", "bus", "truck"]

    elif "vehicle" in query:
        target = [
            "car", "bus", "motorcycle",
            "truck", "bicycle", "train"
        ]

    elif "motorcycle" in query:
        target = ["motorcycle"]

    elif "bicycle" in query:
        target = ["bicycle"]

    elif "bus" in query:
        target = ["bus"]

    elif "car" in query:
        target = ["car"]

    elif "truck" in query:
        target = ["truck"]

    elif "train" in query:
        target = ["train"]

    elif "person" in query or "people" in query:
        target = ["person"]

    else:
        target = None

    # 8. Convert query into embedding
    query_vector = model.encode(
        [query],
        convert_to_numpy=True
    ).astype("float32")

    # 9. Search records
    if target is not None:

        matching_indices = [
            i for i, name in enumerate(object_names)
            if name in target
        ]

        if matching_indices:

            # Combined category search
            if len(target) > 1:

                print("\n--- Vehicle Detection Results ---")

                for vehicle_type in target:

                    matching_docs = [
                        documents[i]
                        for i, name in enumerate(object_names)
                        if name == vehicle_type
                    ]

                    if matching_docs:
                        print(f"\n{vehicle_type.upper()}:")

                        print(matching_docs[0])

                    else:
                        print(
                            f"\nNo {vehicle_type} detections found."
                        )

            # Individual object search
            else:

                selected_vectors = vectors[matching_indices]

                selected_documents = [
                    documents[i] for i in matching_indices
                ]

                search_index = faiss.IndexFlatL2(384)
                search_index.add(selected_vectors)

                distances, indices = search_index.search(
                    query_vector,
                    min(5, len(selected_documents))
                )

                print("\n--- Matching Results ---")

                for i in indices[0]:
                    print(selected_documents[i])

        else:
            print("No matching detections found!")

    # General semantic search
    else:

        distances, indices = index.search(query_vector, 5)

        print("\n--- Matching Results ---")

        for i in indices[0]:
            if i != -1:
                print(documents[i])

else:
    print("No CAM002 records found!")
