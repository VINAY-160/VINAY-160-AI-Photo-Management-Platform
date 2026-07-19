import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


@pytest.fixture()
def client():
    # TestClient must be used as a context manager for lifespan startup
    # (our init_db() call) to actually run — without it, ASGI lifespan
    # events are never triggered and the photos table won't exist yet.
    with TestClient(app) as c:
        yield c


def _sample_image_bytes(seed=1, size=(64, 64)) -> bytes:
    # Solid-color images can produce identical pHashes for different
    # colors (near-zero-frequency content), which made duplicate-
    # detection tests flaky/wrong. Random noise gives each seed a
    # genuinely distinct perceptual hash, matching how real photos behave.
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr, "RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf.read()


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_upload_rejects_unsupported_extension(client):
    files = {"file": ("test.txt", b"not an image", "text/plain")}
    response = client.post("/api/v1/photos/upload", files=files)
    assert response.status_code == 400


def test_upload_and_list_photo(client):
    files = {"file": ("sample.jpg", _sample_image_bytes(), "image/jpeg")}
    upload_response = client.post("/api/v1/photos/upload", files=files)
    assert upload_response.status_code == 200
    body = upload_response.json()
    assert body["status"] in ("indexed", "duplicate")

    list_response = client.get("/api/v1/photos")
    assert list_response.status_code == 200
    assert isinstance(list_response.json(), list)


def test_duplicate_upload_is_flagged(client):
    image_bytes = _sample_image_bytes(seed=101)

    first = client.post(
        "/api/v1/photos/upload",
        files={"file": ("dup1.jpg", image_bytes, "image/jpeg")},
    )
    second = client.post(
        "/api/v1/photos/upload",
        files={"file": ("dup2.jpg", image_bytes, "image/jpeg")},
    )

    assert first.json()["status"] == "indexed"
    assert second.json()["status"] == "duplicate"
    assert second.json()["duplicate_of"] == first.json()["photo_id"]


def test_search_endpoint_returns_results_after_upload(client):
    files = {"file": ("searchable.jpg", _sample_image_bytes(seed=202), "image/jpeg")}
    client.post("/api/v1/photos/upload", files=files)

    response = client.get("/api/v1/search", params={"q": "a blue image"})
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_get_nonexistent_photo_returns_404(client):
    response = client.get("/api/v1/photos/999999")
    assert response.status_code == 404
