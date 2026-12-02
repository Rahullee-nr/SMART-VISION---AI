# SmartVision AI – Intelligent Surveillance System

## Project Overview
SmartVision AI is an AI-powered surveillance system that combines YOLO object detection, Retrieval-Augmented Generation (RAG), and Gemini AI.

It detects objects in video footage, stores detection information using Firebase Firestore, and allows users to ask questions about detection records through an AI assistant.

## Screenshots

### Dashboard
![SmartVision AI Dashboard](screenshot/dashboard.png)

### AI Assistant
![SmartVision AI Assistant](screenshot/ai-assistant.png)

## Technologies Used
- Python
- YOLO26 – Object detection
- OpenCV – Video processing and camera access
- Firebase Firestore – Cloud database
- Sentence Transformers – Text embeddings
- FAISS – Vector similarity search
- RAG – Information retrieval and generation
- Google Gemini AI – AI-powered answers
- Streamlit – Web application dashboard

## Main Features
- Object detection from prerecorded videos
- Detection of people, cars, buses, motorcycles and other objects
- Detection information storage in Firebase
- Text embedding generation using Sentence Transformers
- Similarity search using FAISS
- AI assistant powered by Gemini
- Interactive Streamlit dashboard with detection statistics

## Project Architecture

1. YOLO detects objects from video frames.
2. Python prepares detection information.
3. Firebase stores detection records.
4. Sentence Transformers converts text into embeddings.
5. FAISS retrieves relevant records.
6. RAG provides relevant context to Gemini.
7. Gemini generates answers for user questions.
8. Streamlit displays the dashboard and AI assistant.

## Project Structure

```text
SMARTVISION_AI/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
│
├── cloud/
│   └── firebase_test.py
│
├── detection/
│   ├── camera_test.py
│   ├── check_video_classes.py
│   ├── firebase_detection.py
│   ├── save_detection.py
│   ├── test_yolo.py
│   └── video_test.py
│
└── rag/
    ├── check_objects.py
    ├── firebase_retriever.py
    ├── gemini_test.py
    ├── search_saved_index.py
    └── smartvision_rag.py
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd SMARTVISION_AI
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

1. Create a `.env` file using `.env.example` as a template.
2. Add your own Gemini API key.
3. Configure your own Firebase project and Firestore credentials.
4. Place the required YOLO model weights in the project root.
5. Generate or obtain the required FAISS index and metadata files.

Never upload API keys or Firebase service account credentials to GitHub.

## Run the Application

```bash
streamlit run app.py
```

## Current Project Status

The current implementation processes prerecorded videos and provides an AI assistant for querying saved detection records.

Live webcam integration and real-time surveillance features are planned as future improvements.

## Learning Outcomes

- Computer Vision and object detection
- Video processing with OpenCV
- Cloud database integration
- Text embeddings and vector search
- Retrieval-Augmented Generation
- Generative AI integration
- Building an interactive application with Streamlit

## Author
Rahul NR