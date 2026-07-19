"""
Shared test fixtures.

The CLIP embedding model is downloaded from the Hugging Face Hub on
first use. An automated test suite (run in CI, in Docker builds, or by
an evaluator with no internet at that moment) should never depend on
that network call succeeding — so we replace the embedding functions
with cheap deterministic stand-ins for all tests. This keeps the suite
fast and hermetic; real embedding quality is a separate, manual concern
that the actual running app still exercises.
"""
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def isolate_database(tmp_path, monkeypatch):
    """
    Without this, every test shares the same on-disk SQLite file (and
    Chroma collection), so upload counts, duplicate detection, and
    cluster IDs leak between tests and make results order-dependent.
    Point each test at its own throwaway SQLite file and Chroma dir.
    """
    db_path = tmp_path / "test.db"
    chroma_path = tmp_path / "chroma"

    monkeypatch.setattr("app.core.database.engine", None)  # placeholder, replaced below
    import app.core.database as database_module
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    test_engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    database_module.engine = test_engine
    database_module.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    database_module.Base.metadata.create_all(bind=test_engine)

    monkeypatch.setattr("app.services.vector_store._client", None)
    monkeypatch.setattr("app.services.vector_store._collection", None)
    monkeypatch.setattr("app.services.vector_store.CHROMA_PERSIST_DIR", str(chroma_path))

    yield


@pytest.fixture(autouse=True)
def mock_clip_embeddings(monkeypatch):
    def _fake_embed_image(image_path):
        # Deterministic pseudo-embedding derived from the file's bytes,
        # so identical images still yield identical vectors (useful for
        # any test that checks embedding-based behavior).
        with open(image_path, "rb") as f:
            data = f.read()
        seed = sum(data) % (2**32)
        rng = np.random.default_rng(seed)
        vec = rng.normal(size=512)
        return vec / np.linalg.norm(vec)

    def _fake_embed_text(query):
        seed = sum(query.encode()) % (2**32)
        rng = np.random.default_rng(seed)
        vec = rng.normal(size=512)
        return vec / np.linalg.norm(vec)

    monkeypatch.setattr("app.services.embeddings.embed_image", _fake_embed_image)
    monkeypatch.setattr("app.services.embeddings.embed_text", _fake_embed_text)
    # ingestion.py imports the module, not the function, so patch there too.
    monkeypatch.setattr("app.services.ingestion.embeddings.embed_image", _fake_embed_image)
