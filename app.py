
import streamlit as st
import pickle
from collections import Counter
import os
import faiss
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai


# Load AI components only once
@st.cache_resource
def load_ai_components():

    # Load Gemini API key
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key not found!")

    client = genai.Client(api_key=api_key)

    # Load FAISS index
    index = faiss.read_index(
        "rag_index/smartvision.index"
    )

    # Load detection metadata
    with open("rag_index/metadata.pkl", "rb") as file:
        metadata = pickle.load(file)

    # Load embedding model
    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return client, index, metadata, embedding_model


# Page configuration
st.set_page_config(
    page_title="SmartVision AI",
    page_icon="👁️",
    layout="wide"
)

# Load detection metadata
with open("rag_index/metadata.pkl", "rb") as file:
    metadata = pickle.load(file)

object_names = metadata["object_names"]

# Calculate statistics
object_counts = Counter(object_names)

total_detections = sum(object_counts.values())

vehicle_types = [
    "car", "bus", "motorcycle",
    "truck", "bicycle", "train"
]

total_vehicles = sum(
    object_counts.get(name, 0)
    for name in vehicle_types
)

# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "AI Assistant", "About"]
)

# Main dashboard
st.title("👁️ SmartVision AI")
st.subheader("Intelligent AI Surveillance System")

if page == "Dashboard":

    st.header("Surveillance Dashboard")

    # Metric cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Detections", total_detections)
    col2.metric("Total Vehicles", total_vehicles)
    col3.metric("Persons Detected", object_counts.get("person", 0))
    col4.metric("Object Categories", len(object_counts))

    st.divider()

    # Detection chart
    st.subheader("Object Detection Analysis")

    chart_data = {
        name: count
        for name, count in object_counts.most_common(10)
    }

    st.bar_chart(chart_data)

    # Detection table
    st.subheader("Detection Details")

    st.dataframe(
        [
            {"Object": name, "Count": count}
            for name, count in object_counts.most_common()
        ],
        use_container_width=True
    )

elif page == "AI Assistant":

    st.header("🤖 SmartVision AI Assistant")

    # Load AI components
    client, index, metadata, embedding_model = load_ai_components()

    documents = metadata["documents"]

    st.success("AI Assistant is ready!")

    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display previous messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Chat input
    user_query = st.chat_input(
        "Ask SmartVision AI about detections..."
    )

    if user_query:

        # Display user question
        st.session_state.messages.append({
            "role": "user",
            "content": user_query
        })

        # Convert question into embedding
        query_vector = embedding_model.encode(
            [user_query],
            convert_to_numpy=True
        ).astype("float32")

        # Retrieve relevant records
        distances, indices = index.search(
            query_vector, 10
        )

        context = "\n".join(
            documents[i]
            for i in indices[0]
            if i != -1
        )

        # Prepare complete statistics
        object_counts = Counter(metadata["object_names"])

        statistics = "\n".join(
            f"{name}: {count}"
            for name, count in object_counts.most_common()
        )

        # Gemini prompt
        prompt = f"""
        You are SmartVision AI, an intelligent
        surveillance assistant.

        Detection statistics:
        {statistics}

        Relevant detection records:
        {context}

        User question:
        {user_query}

        Instructions:
        - Use statistics for counting questions.
        - Use detection records for specific details.
        - Do not invent information.
        - Give clear and simple answers.
        """

        # Generate Gemini response
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )

            answer = response.text

        except Exception as e:
            answer = f"Sorry, AI service error: {e}"

        # Save AI response
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        st.rerun()


elif page == "About":

    st.header("About SmartVision AI")

    st.write("""
    SmartVision AI is an intelligent surveillance
    system developed using:

    - YOLO for object detection
    - Firebase for data storage
    - FAISS for vector search
    - RAG for information retrieval
    - Google Gemini for AI responses
    - Streamlit for the web dashboard
    """)
