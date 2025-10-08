# Quality and model configuration

# Quality mode default (UI hint); backend uses request flag
QUALITY_MODE = True

# GPT4All model filename (can override via GPT4ALL_MODEL env var)
GPT4ALL_MODEL = "nous-hermes-llama2-13b.Q4_0.gguf"

# Emotion model (Hugging Face transformers)
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"

# Embedding model for retrieval
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Emotions selection
EMOTION_MIN_SCORE = 0.2

# Standard vs Quality limits
STANDARD_EMOTION_MAX_COUNT = 2
QUALITY_EMOTION_MAX_COUNT = 3

STANDARD_RETRIEVAL_TOP_K = 3
QUALITY_RETRIEVAL_TOP_K = 5

STANDARD_MAX_TOKENS_DRAFT = 200
QUALITY_MAX_TOKENS_DRAFT = 300

STANDARD_MAX_TOKENS_FINAL = 350
QUALITY_MAX_TOKENS_FINAL = 500

STANDARD_USE_MULTIPASS = False
QUALITY_USE_MULTIPASS = True

# Data directory
DATA_DIR_NAME = "data"

# Readiness / warmup
WARMUP_ON_STARTUP = True

# CORS
CORS_ALLOW_ORIGINS = [
    "http://127.0.0.1:8501",
    "http://localhost:8501",
]
