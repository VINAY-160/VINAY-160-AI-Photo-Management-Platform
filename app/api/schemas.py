from datetime import datetime

from pydantic import BaseModel


class PhotoOut(BaseModel):
    id: int
    filename: str
    thumbnail_path: str | None
    duplicate_of_id: int | None
    face_cluster_id: int | None
    category: str | None
    width: int | None
    height: int | None
    created_at: datetime

    class Config:
        from_attributes = True


class IngestResult(BaseModel):
    photo_id: int
    status: str
    duplicate_of: int | None = None
    faces_found: int | None = None
    clusters: list[int] | None = None


class SearchResult(BaseModel):
    photo_id: int
    score: float
    filename: str | None = None


class ClusterOut(BaseModel):
    cluster_id: int
    photo_count: int
    sample_photo_ids: list[int]
