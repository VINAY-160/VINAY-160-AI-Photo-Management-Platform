"""
Duplicate / near-duplicate detection using perceptual hashing (pHash).

Why pHash over exact MD5/SHA hashing: users' "duplicates" are usually
re-saves, re-compressions, or slight crops/resizes of the same photo —
byte-identical hashing misses all of these. pHash is robust to those
transforms because it hashes the low-frequency DCT structure of the
image rather than raw bytes.
"""
from pathlib import Path
from typing import Optional

import imagehash
from PIL import Image

from app.core.config import DUPLICATE_HAMMING_THRESHOLD, PHASH_SIZE


def compute_phash(image_path: Path) -> str:
    """Return the perceptual hash of an image as a hex string."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        phash = imagehash.phash(img, hash_size=PHASH_SIZE)
    return str(phash)


def hamming_distance(hash_a: str, hash_b: str) -> int:
    return imagehash.hex_to_hash(hash_a) - imagehash.hex_to_hash(hash_b)


def find_duplicate(
    new_hash: str,
    existing_hashes: dict[int, str],
    threshold: int = DUPLICATE_HAMMING_THRESHOLD,
) -> Optional[int]:
    """
    Compare a new photo's hash against all existing photo hashes.
    Returns the photo_id of the closest match within `threshold`,
    or None if no near-duplicate exists.

    existing_hashes: {photo_id: phash_str}
    """
    best_id, best_dist = None, threshold + 1
    for photo_id, existing_hash in existing_hashes.items():
        dist = hamming_distance(new_hash, existing_hash)
        if dist <= threshold and dist < best_dist:
            best_id, best_dist = photo_id, dist
    return best_id
