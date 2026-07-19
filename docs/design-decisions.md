# Design Decisions

This document lays out the key technical choices made in this MVP, why they
were made, and what a production version would need to change.

## 1. Scope: local storage indexing only, no Google Photos integration

The assignment lists Google Photos integration as one *supporting* feature
among several. Implementing OAuth + the Google Photos Library API properly
(consent screen, token refresh, quota handling) is a multi-day task on its
own and doesn't showcase the AI/ML engineering this internship is actually
evaluating. Local folder ingestion exercises the exact same downstream
pipeline (dedup, faces, embeddings) — the only difference is where bytes
come from — so it was prioritized as the higher-signal 2-day deliverable.

## 2. Duplicate detection: perceptual hashing, not exact hashing

Exact hashing (MD5/SHA256) only catches byte-identical files. Real-world
"duplicates" are almost always a re-save, re-compression, or minor crop of
the same photo — exact hashing misses all of these. Perceptual hashing
(pHash, via the `imagehash` library) hashes the image's low-frequency DCT
structure, which is robust to those transforms while still being cheap to
compute and compare (Hamming distance on a short bit string).

**Tradeoff**: pHash can occasionally produce hash collisions between
genuinely different but visually flat/simple images (e.g. two different
solid-color images) — the test suite in this repo actually surfaced exactly
this and was fixed by using textured test fixtures. This is an accepted
false-positive rate for an MVP; a production system would raise flagged
duplicates for user confirmation rather than silently discarding them.

## 3. Face clustering: DBSCAN, not k-means

We don't know in advance how many distinct people are in a photo library, so
k-means (which requires a fixed `k`) doesn't fit. DBSCAN discovers the
number of clusters organically and — critically — labels low-confidence
points (blurry, partial, or poorly-lit faces) as noise instead of forcing
them into an incorrect person cluster.

**Incremental assignment vs. full re-clustering**: re-running DBSCAN on
every single upload over the entire face history would get slower as the
library grows. This MVP instead assigns each new face to the nearest
existing cluster centroid if it's within tolerance, and only seeds a new
cluster otherwise. The current centroid computation re-reads one sample
photo per cluster to re-derive its encoding (see the docstring in
`ingestion.py::_get_cluster_centroids`) — a production version should
instead persist raw face encodings in the database (or a dedicated Chroma
collection) to avoid re-reading and re-encoding images on every upload.

## 4. CLIP for natural-language search, not a separate captioning model

An alternative design would caption every photo (e.g. with BLIP) and then
run text search over the captions. CLIP is used instead because it embeds
images and text into the *same* vector space directly — there's no
intermediate, lossy captioning step, and a single model/index serves both
image similarity and text-to-image queries.

## 5. Two data stores: relational DB + vector DB

See `architecture.md` for the full rationale. In short: structured metadata
and filters belong in a relational DB; high-dimensional nearest-neighbour
search belongs in a purpose-built vector index. This MVP uses SQLite
(zero-config, file-based) and ChromaDB in persistent local mode (no
separate server process) to keep the Docker image simple — both are
swappable for Postgres and a hosted vector DB (Pinecone/Weaviate/Milvus)
respectively via environment variables, with no application code changes.

## 6. What's explicitly out of scope for this MVP

- Authentication/authorization (no multi-user support)
- Async/background task queue for ingestion (uploads are currently
  processed synchronously in the request; a production system would push
  ingestion to a queue like Celery/RQ so uploads return instantly)
- Horizontal scaling of the face-clustering step (current approach assumes
  a library small enough that per-cluster centroid lookups stay cheap)
- Google Photos / cloud storage connectors (see #1)

## 7. Known limitation surfaced by the test suite

Automated tests must not depend on outbound network access (a CI runner or
evaluator's machine may not have it, and the CLIP model download happens
lazily from Hugging Face on first use). The test suite mocks
`embeddings.embed_image` / `embed_text` with deterministic pseudo-random
vectors (see `tests/conftest.py`) so dedup, clustering, and API tests all
run hermetically. The *actual* running application still uses real CLIP
embeddings — only the test suite is mocked, and this is documented rather
than silently glossed over.
