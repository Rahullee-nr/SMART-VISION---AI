
import os
from dotenv import load_dotenv
from google import genai

# 1. Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env file!")

# 2. Connect to Gemini
client = genai.Client(api_key=api_key)

print("Gemini connected successfully!")

# 3. Test AI response
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explain artificial intelligence in two simple sentences."
)

print("\nGemini Response:")
print(response.text)

client.close()
