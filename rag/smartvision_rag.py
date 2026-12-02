
import os
import pickle
import faiss
import numpy as np

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai

# 1. Load Gemini API key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=api_key)

# 2. Load saved FAISS index
index = faiss.read_index("rag_index/smartvision.index")

# 3. Load detection metadata
with open("rag_index/metadata.pkl", "rb") as file:
    metadata = pickle.load(file)

documents = metadata["documents"]
object_names = metadata["object_names"]


from collections import Counter

# Count all detected objects
object_counts = Counter(object_names)

print("\n--- Detection Statistics ---")

for object_name, count in object_counts.most_common():
    print(f"{object_name}: {count}")

print("\nTotal detections:", sum(object_counts.values()))


print("FAISS index loaded!")
print("Detection metadata loaded!")

# 4. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded!")

# 5. Ask user question
query = input("\nAsk SmartVision AI: ")

# 6. Convert question into vector
query_vector = model.encode(
    [query],
    convert_to_numpy=True
).astype("float32")

# 7. Search relevant records
distances, indices = index.search(query_vector, 10)

retrieved_documents = []

for i in indices[0]:
    if i != -1:
        retrieved_documents.append(documents[i])

# 8. Prepare context for Gemini
# Prepare complete detection statistics
statistics_context = "\n".join(
    f"{name}: {count}"
    for name, count in object_counts.most_common()
)
context = "\n".join(retrieved_documents)


prompt = f"""
You are SmartVision AI, an intelligent surveillance assistant.

Complete detection statistics:
{statistics_context}

Relevant detection records:
{context}

User question:
{query}

Instructions:
- Use the complete detection statistics for counting questions.
- Use relevant detection records for specific detection details.
- Do not invent information.
- Give clear and simple answers.
"""


# 9. Generate answer using Gemini
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

# 10. Display answer
print("\n--- SmartVision AI Answer ---")
print(response.text)

client.close()
