# Architecture

## System diagram

```mermaid
flowchart TD
    Client[Client / Postman / UI] -->|POST /photos/upload| API[FastAPI App]

    subgraph Ingestion Pipeline
        API --> Hash[Perceptual Hash - pHash]
        Hash --> DupCheck{Near-duplicate<br/>found in DB?}
        DupCheck -- yes --> MarkDup[Mark as duplicate<br/>store thumbnail only]
        DupCheck -- no --> Faces[Face Detection<br/>face_recognition / dlib]
        Faces --> ClusterAssign[Assign to nearest<br/>existing person-cluster<br/>DBSCAN centroids]
        ClusterAssign --> Embed[CLIP Image Embedding]
        Embed --> VectorDB[(ChromaDB<br/>vector store)]
        ClusterAssign --> RelDB[(SQLite / Postgres<br/>Photo + Face metadata)]
        MarkDup --> RelDB
    end

    API -->|GET /search?q=...| EmbedText[CLIP Text Embedding]
    EmbedText --> VectorDB
    VectorDB -->|nearest neighbours| API

    API -->|GET /clusters| RelDB
    API -->|GET /duplicates| RelDB
```

## Data flow: uploading a photo

1. Client uploads a file to `POST /api/v1/photos/upload`.
2. The file is saved to disk under `storage/uploads/<uuid>.<ext>`.
3. **pHash** is computed and compared (Hamming distance) against every
   existing photo's hash.
   - If a near-duplicate is found (distance ≤ threshold), the photo is
     recorded with `duplicate_of_id` set and the pipeline stops early —
     no face/embedding compute is wasted on something already indexed.
4. Otherwise, the pipeline continues:
   - **Face detection** finds every face and its 128-d encoding.
   - Each face encoding is compared to existing cluster centroids; it
     joins the closest cluster within tolerance, or seeds a brand-new
     cluster (new person) if nothing matches.
   - A **CLIP embedding** of the whole image is computed and upserted
     into ChromaDB, keyed by `photo_id`.
5. All metadata (hash, cluster assignment, face bounding boxes, thumbnail
   path) is persisted to the relational DB.

## Data flow: natural-language search

1. Client calls `GET /search?q=a dog running on the beach`.
2. The query text is embedded with the **same CLIP model** used for images
   — this is what makes text-to-image search possible without a separate
   captioning step.
3. ChromaDB performs a cosine-similarity nearest-neighbour lookup over all
   stored photo embeddings and returns the top-K matches with scores.

## Why two databases instead of one

- **Relational DB (SQLite/Postgres)**: source of truth for structured
  metadata — duplicate relationships, cluster IDs, filters, joins. Simple
  `WHERE`/`GROUP BY` queries are the natural fit here.
- **Vector DB (Chroma)**: purpose-built for high-dimensional nearest-neighbour
  search (HNSW index), which a relational DB would do very poorly at scale.

Splitting these lets each store do what it's actually good at, at the cost
of a `photo_id` needing to be kept in sync across both — an acceptable
tradeoff at this scale (see `design-decisions.md` for when this would need
to change).
