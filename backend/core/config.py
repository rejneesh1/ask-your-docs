import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")  # Hugging Face Router API key
MAX_CONTEXT_CHARS = 2000  # truncate long PDFs for chat models
