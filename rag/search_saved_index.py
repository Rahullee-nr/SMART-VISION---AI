
import faiss
import pickle
from sentence_transformers import SentenceTransformer

# 1. Load saved FAISS index
index = faiss.read_index("rag_index/smartvision.index")

print("FAISS index loaded successfully!")

# 2. Load saved metadata
with open("rag_index/metadata.pkl", "rb") as file:
    metadata = pickle.load(file)

documents = metadata["documents"]
object_names = metadata["object_names"]

print("Metadata loaded successfully!")
print("Total records:", len(documents))

# 3. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded!")

# 4. Ask user query
query = input("\nAsk SmartVision AI: ").lower()

# 5. Identify requested object
if "motorcycle" in query:
    target = ["motorcycle"]
elif "bicycle" in query:
    target = ["bicycle"]
elif "car" in query:
    target = ["car"]
elif "bus" in query:
    target = ["bus"]
elif "truck" in query:
    target = ["truck"]
elif "train" in query:
    target = ["train"]
elif "person" in query or "people" in query:
    target = ["person"]
elif "vehicle" in query:
    target = ["car", "bus", "motorcycle", "truck", "bicycle", "train"]
else:
    target = None

# 6. Convert query into embedding
query_vector = model.encode(
    [query],
    convert_to_numpy=True
).astype("float32")

# 7. Search saved records
if target is not None:

    matching_indices = [
        i for i, name in enumerate(object_names)
        if name in target
    ]

    if matching_indices:

        print("\n--- Matching Results ---")

        if len(target) > 1:
            for vehicle_type in target:
                for i, name in enumerate(object_names):
                    if name == vehicle_type:
                        print(f"\n{vehicle_type.upper()}:")
                        print(documents[i])
                        break
        else:
            selected_vectors = []
            for i in matching_indices:
                selected_vectors.append(i)

            selected_documents = [
                documents[i] for i in matching_indices
            ]

            import numpy as np

            vectors = index.reconstruct_n(0, index.ntotal)
            selected_vectors = vectors[matching_indices]

            search_index = faiss.IndexFlatL2(384)
            search_index.add(selected_vectors)

            distances, indices = search_index.search(
                query_vector,
                min(5, len(selected_documents))
            )

            for i in indices[0]:
                print(selected_documents[i])

    else:
        print("No matching detections found!")

else:
    distances, indices = index.search(query_vector, 5)

    print("\n--- Matching Results ---")

    for i in indices[0]:
        if i != -1:
            print(documents[i])
