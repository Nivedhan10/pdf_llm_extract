import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# FREE MODEL FOR TESTING
# Using Gemini Vision model - must be vision-capable
MODEL_NAME = "gemini-1.5-pro"

# DEMO MODE (NO CRASH IF NO QUOTA)
# Set to False to enable the local Ollama LLM for real extraction (ensure Ollama running)
DEMO_MODE = False

# Vision LLM config (set these in your environment)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_ENDPOINT = os.getenv("GEMINI_ENDPOINT")  # e.g., https://generativelanguage.googleapis.com/v1beta2
CLAUDE_API_KEY = os.getenv("CLAUDE_API_KEY")
CLAUDE_ENDPOINT = os.getenv("CLAUDE_ENDPOINT")  # e.g., https://api.anthropic.com

# LLM preference: 'auto' will prefer Gemini vision, then Claude vision, then Ollama
LLM_PREFERENCE = os.getenv("LLM_PREFERENCE", "auto")

OCR_LANGUAGE = "eng"
