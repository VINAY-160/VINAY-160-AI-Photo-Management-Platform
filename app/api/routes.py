import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.api.schemas import ClusterOut, IngestResult, PhotoOut, SearchResult
from app.core.config import UPLOAD_DIR
from app.core.database import FaceEmbeddingRecord, Photo, get_db
from app.services import embeddings, ingestion, vector_store

router = APIRouter()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@router.post("/photos/upload", response_model=IngestResult)
def upload_photo(file: UploadFile, db: Session = Depends(get_db)):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    # Random prefix avoids filename collisions from different source folders/devices.
    dest_name = f"{uuid.uuid4().hex}{ext}"
    dest_path = UPLOAD_DIR / dest_name
    with dest_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    result = ingestion.ingest_photo(db, dest_path)
    return IngestResult(**result)


@router.get("/photos", response_model=list[PhotoOut])
def list_photos(
    skip: int = 0,
    limit: int = 50,
    cluster_id: int | None = None,
    exclude_duplicates: bool = True,
    db: Session = Depends(get_db),
):
    query = db.query(Photo)
    if exclude_duplicates:
        query = query.filter(Photo.duplicate_of_id.is_(None))
    if cluster_id is not None:
        query = query.filter(Photo.face_cluster_id == cluster_id)
    return query.order_by(Photo.created_at.desc()).offset(skip).limit(limit).all()


@router.get("/photos/{photo_id}", response_model=PhotoOut)
def get_photo(photo_id: int, db: Session = Depends(get_db)):
    photo = db.query(Photo).filter(Photo.id == photo_id).first()
    if not photo:
        raise HTTPException(404, "Photo not found")
    return photo


@router.delete("/photos/{photo_id}")
def delete_photo(photo_id: int, db: Session = Depends(get_db)):
    photo = db.query(Photo).filter(Photo.id == photo_id).first()
    if not photo:
        raise HTTPException(404, "Photo not found")

    Path(photo.filepath).unlink(missing_ok=True)
    if photo.thumbnail_path:
        Path(photo.thumbnail_path).unlink(missing_ok=True)
    vector_store.delete_embedding(photo_id)
    db.query(FaceEmbeddingRecord).filter(FaceEmbeddingRecord.photo_id == photo_id).delete()
    db.delete(photo)
    db.commit()
    return {"deleted": photo_id}


@router.get("/photos/{photo_id}/thumbnail")
def get_thumbnail(photo_id: int, db: Session = Depends(get_db)):
    photo = db.query(Photo).filter(Photo.id == photo_id).first()
    if not photo or not photo.thumbnail_path or not Path(photo.thumbnail_path).exists():
        raise HTTPException(404, "Thumbnail not found")
    return FileResponse(photo.thumbnail_path, media_type="image/jpeg")


@router.get("/search", response_model=list[SearchResult])
def search_photos(q: str = Query(..., min_length=1), top_k: int = 10, db: Session = Depends(get_db)):
    """
    Natural-language photo search, e.g. /search?q=dog playing on a beach
    Embeds the query text with CLIP and finds nearest photo embeddings.
    """
    query_embedding = embeddings.embed_text(q)
    hits = vector_store.query_by_embedding(query_embedding, top_k=top_k)
    return [
        SearchResult(photo_id=h["photo_id"], score=h["score"], filename=h["metadata"].get("filename"))
        for h in hits
    ]


@router.get("/clusters", response_model=list[ClusterOut])
def list_clusters(db: Session = Depends(get_db)):
    """
    One entry per detected person-cluster, with a photo count and a
    few sample photo_ids so a UI can render a "People" grid.
    """
    rows = (
        db.query(FaceEmbeddingRecord.cluster_id, func.count(func.distinct(FaceEmbeddingRecord.photo_id)))
        .filter(FaceEmbeddingRecord.cluster_id.isnot(None))
        .group_by(FaceEmbeddingRecord.cluster_id)
        .all()
    )

    clusters = []
    for cluster_id, count in rows:
        samples = (
            db.query(FaceEmbeddingRecord.photo_id)
            .filter(FaceEmbeddingRecord.cluster_id == cluster_id)
            .limit(5)
            .all()
        )
        clusters.append(
            ClusterOut(
                cluster_id=cluster_id,
                photo_count=count,
                sample_photo_ids=[s[0] for s in samples],
            )
        )
    return clusters


@router.get("/duplicates", response_model=list[PhotoOut])
def list_duplicates(db: Session = Depends(get_db)):
    return db.query(Photo).filter(Photo.duplicate_of_id.isnot(None)).all()
