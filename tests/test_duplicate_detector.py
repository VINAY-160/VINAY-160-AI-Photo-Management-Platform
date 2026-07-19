from pathlib import Path

import numpy as np
from PIL import Image

from app.services.duplicate_detector import compute_phash, find_duplicate, hamming_distance


def _make_test_image(path: Path, seed: int, size=(64, 64)):
    # A flat solid-color image has a near-zero-frequency DCT, so different
    # solid colors can collide to the same pHash. Real photos always have
    # texture/structure, so tests use per-pixel random noise (seeded for
    # reproducibility) to reflect that.
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, "RGB").save(path)


def test_identical_images_have_zero_hamming_distance(tmp_path):
    img_path = tmp_path / "a.jpg"
    _make_test_image(img_path, seed=1)

    h1 = compute_phash(img_path)
    h2 = compute_phash(img_path)

    assert hamming_distance(h1, h2) == 0


def test_different_images_have_nonzero_distance(tmp_path):
    img1 = tmp_path / "img1.jpg"
    img2 = tmp_path / "img2.jpg"
    _make_test_image(img1, seed=1)
    _make_test_image(img2, seed=99)

    h1 = compute_phash(img1)
    h2 = compute_phash(img2)

    assert hamming_distance(h1, h2) > 0


def test_find_duplicate_detects_close_match(tmp_path):
    original = tmp_path / "orig.jpg"
    resave = tmp_path / "resave.jpg"
    _make_test_image(original, seed=7)

    # Simulate a "re-save" of the same image (slightly different encoding
    # settings), which is the realistic duplicate scenario pHash targets.
    with Image.open(original) as img:
        img.save(resave, "JPEG", quality=60)

    new_hash = compute_phash(resave)
    existing = {1: compute_phash(original)}

    match = find_duplicate(new_hash, existing, threshold=10)
    assert match == 1


def test_find_duplicate_returns_none_when_no_match(tmp_path):
    img = tmp_path / "unique.jpg"
    _make_test_image(img, seed=42)

    new_hash = compute_phash(img)
    # A hash of all zero bits sits maximally far from a random-noise image's
    # hash, so with a tight threshold this should not register as a match.
    existing = {1: "0000000000000000"}

    match = find_duplicate(new_hash, existing, threshold=2)
    assert match is None
