import os

INVALID_SCENE_ID = []

# OpenAI or an OpenAI-compatible endpoint.
END_POINT = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")
