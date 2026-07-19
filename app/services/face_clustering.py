"""
Face detection + clustering.

Pipeline:
  1. Detect all faces in a photo and compute a 128-d encoding per face
     (face_recognition, built on dlib's ResNet face-encoder).
  2. Store every face encoding.
  3. Periodically (or on-demand) re-cluster ALL stored encodings with
     DBSCAN. DBSCAN is used instead of k-means because we don't know
     the number of distinct people in advance, and it naturally labels
     low-density points (blurry/partial faces) as noise (-1) instead of
     forcing them into a person cluster.
"""
from pathlib import Path
from typing import Optional

import face_recognition
import numpy as np
from sklearn.cluster import DBSCAN

from app.core.config import FACE_CLUSTER_EPS, FACE_CLUSTER_MIN_SAMPLES, FACE_DETECTION_MODEL


def detect_faces(image_path: Path) -> list[dict]:
    """
    Detect faces in an image and return a list of:
      {"encoding": np.ndarray(128,), "bbox": (top, right, bottom, left)}
    """
    image = face_recognition.load_image_file(str(image_path))
    locations = face_recognition.face_locations(image, model=FACE_DETECTION_MODEL)
    encodings = face_recognition.face_encodings(image, known_face_locations=locations)

    faces = []
    for bbox, encoding in zip(locations, encodings):
        faces.append({"encoding": encoding, "bbox": bbox})
    return faces


def cluster_faces(
    encodings: list[np.ndarray],
    eps: float = FACE_CLUSTER_EPS,
    min_samples: int = FACE_CLUSTER_MIN_SAMPLES,
) -> list[int]:
    """
    Cluster a list of face encodings into person-clusters.
    Returns a list of cluster labels (same order as input), where -1
    means "no confident cluster" (treated as its own singleton person
    downstream rather than discarded).
    """
    if not encodings:
        return []

    X = np.array(encodings)
    # face_recognition encodings compare well under euclidean distance;
    # DBSCAN with euclidean metric mirrors the same distance used by
    # face_recognition.compare_faces / face_distance.
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean").fit_predict(X)
    return labels.tolist()


def best_match_cluster(
    new_encoding: np.ndarray,
    cluster_centroids: dict[int, np.ndarray],
    tolerance: float = 0.6,
) -> Optional[int]:
    """
    Incremental alternative to full re-clustering: compare a new face
    encoding against existing cluster centroids and assign it to the
    closest one within tolerance, or None if it looks like a new person.
    Useful so we don't have to re-run DBSCAN on every single upload.
    """
    if not cluster_centroids:
        return None

    cluster_ids = list(cluster_centroids.keys())
    centroids = np.array([cluster_centroids[c] for c in cluster_ids])
    distances = np.linalg.norm(centroids - new_encoding, axis=1)
    best_idx = int(np.argmin(distances))

    if distances[best_idx] <= tolerance:
        return cluster_ids[best_idx]
    return None
