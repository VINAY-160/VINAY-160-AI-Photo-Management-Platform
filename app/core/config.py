"""
Central configuration for the AI Photo Management Platform.
Reads from environment variables with sensible local defaults.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Storage
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", BASE_DIR / "storage" / "uploads"))
THUMBNAIL_DIR = Path(os.getenv("THUMBNAIL_DIR", BASE_DIR / "storage" / "thumbnails"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
THUMBNAIL_DIR.mkdir(parents=True, exist_ok=True)

# Database (metadata store)
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'storage' / 'photos.db'}")

# Vector DB (Chroma, persistent local mode)
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", str(BASE_DIR / "storage" / "chroma"))
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "photo_embeddings")

# CLIP model for image <-> text embeddings (natural language search)
CLIP_MODEL_NAME = os.getenv("CLIP_MODEL_NAME", "clip-ViT-B-32")

# Face recognition
FACE_DETECTION_MODEL = os.getenv("FACE_DETECTION_MODEL", "hog")  # "hog" (CPU) or "cnn" (GPU)
FACE_MATCH_TOLERANCE = float(os.getenv("FACE_MATCH_TOLERANCE", "0.6"))
FACE_CLUSTER_EPS = float(os.getenv("FACE_CLUSTER_EPS", "0.45"))
FACE_CLUSTER_MIN_SAMPLES = int(os.getenv("FACE_CLUSTER_MIN_SAMPLES", "2"))

# Duplicate detection
PHASH_SIZE = int(os.getenv("PHASH_SIZE", "8"))
DUPLICATE_HAMMING_THRESHOLD = int(os.getenv("DUPLICATE_HAMMING_THRESHOLD", "5"))

# API
API_TITLE = "AI Photo Management Platform"
API_VERSION = "0.1.0"
