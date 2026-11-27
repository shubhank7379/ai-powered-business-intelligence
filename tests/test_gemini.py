

import os
from dotenv import load_dotenv
from google import genai

# Load environment variables from .env
load_dotenv()

# Retrieve Gemini API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )

# Initialize Gemini client
client = genai.Client(api_key=api_key)

# Send the first request to Gemini
response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Explain what a Data Analyst does in simple language."
)

# Display the response
print("\n===== GEMINI API RESPONSE =====\n")
print(response.text)
