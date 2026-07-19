"""
Ingestion pipeline: orchestrates everything that happens to a photo
between "file lands on disk" and "fully searchable/clustered".

Steps per photo:
  1. Save file + generate thumbnail.
  2. Compute pHash -> check for duplicates against existing library.
     If duplicate: record the relationship and STOP (no point spending
     face/embedding compute on something already indexed).
  3. Detect + encode faces -> assign to nearest existing person-cluster
     (or leave for the next full reclustering pass if no close match).
  4. Compute CLIP embedding -> upsert into the vector store for
     natural-language search.
  5. Persist all metadata to the relational DB.
"""
from pathlib import Path

from PIL import Image
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.config import THUMBNAIL_DIR
from app.core.database import FaceEmbeddingRecord, Photo
from app.services import duplicate_detector, embeddings, face_clustering, vector_store

THUMBNAIL_SIZE = (256, 256)


def _make_thumbnail(image_path: Path, photo_id_hint: str) -> Path:
    thumb_path = THUMBNAIL_DIR / f"{photo_id_hint}.jpg"
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img.thumbnail(THUMBNAIL_SIZE)
        img.save(thumb_path, "JPEG", quality=85)
    return thumb_path


def ingest_photo(db: Session, image_path: Path) -> dict:
    """
    Run the full ingestion pipeline on a single photo already saved to
    disk at `image_path`. Returns a summary dict describing what happened
    (new photo / duplicate / faces found / cluster assignments).
    """
    phash = duplicate_detector.compute_phash(image_path)

    existing_hashes = {p.id: p.phash for p in db.query(Photo.id, Photo.phash).all()}
    duplicate_id = duplicate_detector.find_duplicate(phash, dict(existing_hashes))

    with Image.open(image_path) as img:
        width, height = img.size

    photo = Photo(
        filename=image_path.name,
        filepath=str(image_path),
        phash=phash,
        width=width,
        height=height,
        duplicate_of_id=duplicate_id,
    )
    db.add(photo)
    db.commit()
    db.refresh(photo)

    if duplicate_id is not None:
        # Still worth a thumbnail for UI purposes, but skip the expensive
        # face/embedding work — it's already represented by the original.
        photo.thumbnail_path = str(_make_thumbnail(image_path, str(photo.id)))
        db.commit()
        return {"photo_id": photo.id, "status": "duplicate", "duplicate_of": duplicate_id}

    photo.thumbnail_path = str(_make_thumbnail(image_path, str(photo.id)))

    # --- Faces ---
    faces = face_clustering.detect_faces(image_path)
    cluster_centroids = _get_cluster_centroids(db)
    assigned_clusters = set()
    for face in faces:
        cluster_id = face_clustering.best_match_cluster(face["encoding"], cluster_centroids)
        if cluster_id is None:
            cluster_id = _next_cluster_id(db)
        top, right, bottom, left = face["bbox"]
        db.add(
            FaceEmbeddingRecord(
                photo_id=photo.id,
                cluster_id=cluster_id,
                bbox_top=top,
                bbox_right=right,
                bbox_bottom=bottom,
                bbox_left=left,
            )
        )
        assigned_clusters.add(cluster_id)

    if assigned_clusters:
        # A photo can contain multiple people; store the primary/first
        # cluster on the Photo row for quick filtering, full detail lives
        # in FaceEmbeddingRecord.
        photo.face_cluster_id = sorted(assigned_clusters)[0]

    # --- CLIP embedding for NL search ---
    embedding = embeddings.embed_image(image_path)
    vector_store.upsert_embedding(
        photo_id=photo.id,
        embedding=embedding,
        metadata={"filename": photo.filename},
    )

    db.commit()

    return {
        "photo_id": photo.id,
        "status": "indexed",
        "faces_found": len(faces),
        "clusters": sorted(assigned_clusters),
    }


def _get_cluster_centroids(db: Session) -> dict[int, "np.ndarray"]:
    """
    Cheap incremental approximation: average the stored encodings we'd
    need for a true centroid isn't persisted directly (we only persist
    bbox + cluster_id, not the raw encoding, to keep the relational DB
    light) — so for incremental assignment we instead rely on Chroma-less
    direct re-encoding when needed. In this MVP we recompute centroids by
    re-encoding the FIRST face of every known cluster from its saved photo.
    For a production system this should persist encodings in the DB or a
    dedicated face-vector collection to avoid re-reading images.
    """
    import numpy as np

    centroids: dict[int, "np.ndarray"] = {}
    # NOTE: .distinct(column) (distinct ON a specific column) is a
    # Postgres-only construct. On SQLite it's silently ignored, which
    # would previously return one row PER face rather than one per
    # cluster. group_by is the portable way to get exactly one
    # representative photo_id per cluster_id.
    cluster_rows = (
        db.query(FaceEmbeddingRecord.cluster_id, func.min(FaceEmbeddingRecord.photo_id))
        .filter(FaceEmbeddingRecord.cluster_id.isnot(None))
        .group_by(FaceEmbeddingRecord.cluster_id)
        .all()
    )
    for cluster_id, photo_id in cluster_rows:
        photo = db.query(Photo).filter(Photo.id == photo_id).first()
        if not photo:
            continue
        faces = face_clustering.detect_faces(Path(photo.filepath))
        if faces:
            centroids[cluster_id] = np.array(faces[0]["encoding"])
    return centroids


def _next_cluster_id(db: Session) -> int:
    max_id = db.query(FaceEmbeddingRecord.cluster_id).order_by(FaceEmbeddingRecord.cluster_id.desc()).first()
    return (max_id[0] + 1) if max_id and max_id[0] is not None else 0
