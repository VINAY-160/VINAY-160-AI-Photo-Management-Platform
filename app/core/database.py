"""
Metadata database: tracks every ingested photo, its hash, face-cluster
assignment, and basic EXIF-derived info. Vector embeddings themselves
live in Chroma (see vector_store.py) — this DB is the relational
source of truth used for filtering, joins, and duplicate/cluster lookups.
"""
from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import DATABASE_URL

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Photo(Base):
    __tablename__ = "photos"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, unique=True, index=True, nullable=False)
    filepath = Column(String, nullable=False)
    thumbnail_path = Column(String, nullable=True)
    phash = Column(String, index=True, nullable=False)
    duplicate_of_id = Column(Integer, nullable=True)  # points to canonical Photo.id if this is a duplicate
    face_cluster_id = Column(Integer, nullable=True, index=True)  # -1 = noise/no-face, else cluster label
    category = Column(String, nullable=True)  # coarse auto-tag, e.g. "outdoor", "people", "document"
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class FaceEmbeddingRecord(Base):
    """
    One row per detected face (a photo can contain multiple faces).
    Embeddings themselves are also pushed to Chroma for fast similarity
    search; this table keeps the face->photo->cluster relationship queryable
    via plain SQL joins.
    """
    __tablename__ = "face_embeddings"

    id = Column(Integer, primary_key=True, index=True)
    photo_id = Column(Integer, index=True, nullable=False)
    cluster_id = Column(Integer, nullable=True, index=True)
    bbox_top = Column(Integer)
    bbox_right = Column(Integer)
    bbox_bottom = Column(Integer)
    bbox_left = Column(Integer)
    confidence = Column(Float, default=1.0)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
