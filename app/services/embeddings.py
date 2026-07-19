"""
CLIP embedding service.

CLIP maps images and text into the SAME vector space, which is what
makes natural-language photo search possible: we embed every ingested
photo once at upload time, and at query time we embed the user's text
query with the same model and do a nearest-neighbour search. No
separate captioning step is needed.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from app.core.config import CLIP_MODEL_NAME


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    # Loaded lazily and cached: importing/loading CLIP weights is the
    # slowest part of cold start, so we only pay that cost once per process.
    return SentenceTransformer(CLIP_MODEL_NAME)


def embed_image(image_path: Path) -> np.ndarray:
    model = get_model()
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        embedding = model.encode(img, convert_to_numpy=True, normalize_embeddings=True)
    return embedding


def embed_text(query: str) -> np.ndarray:
    model = get_model()
    embedding = model.encode(query, convert_to_numpy=True, normalize_embeddings=True)
    return embedding
