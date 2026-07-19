# AI Photo Management Platform

An intelligent photo management backend built for the PanScience Innovations
AI Engineering assessment (Option 2). It ingests photos and automatically:

- **Detects duplicates / near-duplicates** (re-saves, re-compressions, minor edits)
- **Clusters faces** into "people" groups without any labeled training data
- **Indexes every photo with CLIP embeddings** so it's searchable by natural
  language (e.g. `"a dog on a beach"`) instead of only by filename/date
- **Coarse image categorization** hook (extensible via the same CLIP embeddings)

Local storage indexing is the primary supported source; a Google Photos
connector is intentionally scoped out of this MVP (see `docs/design-decisions.md`).

## Quick start

```bash
docker compose up --build
```

- API: `http://localhost:8000` (Swagger docs at `/docs`)
- **Frontend (Streamlit UI)**: `http://localhost:8501` — upload photos, browse the gallery, run natural-language search, view detected people/clusters, and see flagged duplicates, all without touching curl/Postman.

### Without Docker

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload &
streamlit run frontend/app.py
```

> **Note on first run:** the CLIP model (`clip-ViT-B-32`) is downloaded from
> Hugging Face on first use and cached afterward. This requires outbound
> internet access the first time the container/app starts.

## API overview

| Method | Endpoint                | Description                                  |
|--------|--------------------------|-----------------------------------------------|
| POST   | `/api/v1/photos/upload`  | Upload + fully ingest a photo                 |
| GET    | `/api/v1/photos`         | List indexed photos (filterable by cluster)   |
| GET    | `/api/v1/photos/{id}`    | Get one photo's metadata                       |
| DELETE | `/api/v1/photos/{id}`    | Remove a photo and its embeddings              |
| GET    | `/api/v1/search?q=...`   | Natural-language photo search (CLIP)          |
| GET    | `/api/v1/clusters`       | List detected person-clusters                  |
| GET    | `/api/v1/duplicates`     | List photos flagged as duplicates              |
| GET    | `/health`                | Liveness check                                 |

Example:

```bash
curl -F "file=@/path/to/photo.jpg" http://localhost:8000/api/v1/photos/upload
curl "http://localhost:8000/api/v1/search?q=sunset+over+mountains"
```

## Running tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

The suite (15 tests) covers duplicate detection, face clustering logic, and
full API integration (upload → dedupe → search → 404 handling). CLIP calls
are mocked in tests (see `tests/conftest.py`) so the suite runs offline and
deterministically — no Hugging Face download or GPU needed to validate logic.

## Project structure

```
app/
  main.py                 # FastAPI app + lifespan (DB init)
  core/
    config.py              # Central settings (env-var driven)
    database.py            # SQLAlchemy models (Photo, FaceEmbeddingRecord)
  services/
    duplicate_detector.py  # Perceptual hashing (pHash)
    face_clustering.py     # Face detection + DBSCAN clustering
    embeddings.py           # CLIP image/text embeddings
    vector_store.py         # ChromaDB wrapper for similarity search
    ingestion.py             # Orchestrates the full upload pipeline
  api/
    routes.py               # REST endpoints
    schemas.py               # Pydantic response models
tests/                       # pytest suite (unit + API integration)
frontend/
  app.py                      # Streamlit demo UI (calls the REST API)
  Dockerfile                   # separate lightweight image for the UI
docs/
  architecture.md            # Architecture diagram (Mermaid) + data flow
  design-decisions.md        # Key technical tradeoffs and why
  postman_collection.json    # Importable Postman collection
Dockerfile                    # backend image
docker-compose.yml            # runs backend + frontend together
requirements.txt
```

## Tech stack

- **API**: FastAPI + Uvicorn
- **Metadata DB**: SQLite via SQLAlchemy (swappable for Postgres via `DATABASE_URL`)
- **Vector DB**: ChromaDB (persistent local mode, no separate server process)
- **Face detection/encoding**: `face_recognition` (dlib ResNet encoder)
- **Clustering**: scikit-learn DBSCAN
- **Duplicate detection**: `imagehash` perceptual hashing
- **NL image search**: CLIP via `sentence-transformers`

See `docs/design-decisions.md` for why each of these was chosen over alternatives.
# VINAY-160-AI-Photo-Management-Platform
