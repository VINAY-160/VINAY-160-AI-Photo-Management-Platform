import numpy as np

from app.services.face_clustering import best_match_cluster, cluster_faces


def test_cluster_faces_groups_similar_encodings():
    # Two tight groups of "face encodings" simulating 2 different people,
    # each with small per-photo noise.
    rng = np.random.default_rng(42)
    person_a = rng.normal(loc=0.0, scale=0.01, size=(4, 128))
    person_b = rng.normal(loc=2.0, scale=0.01, size=(4, 128))
    encodings = list(person_a) + list(person_b)

    labels = cluster_faces(encodings, eps=0.5, min_samples=2)

    assert len(labels) == 8
    # All of person_a should share one label, all of person_b another,
    # and the two groups' labels should differ.
    assert len(set(labels[:4])) == 1
    assert len(set(labels[4:])) == 1
    assert labels[0] != labels[4]


def test_cluster_faces_handles_empty_input():
    assert cluster_faces([]) == []


def test_best_match_cluster_finds_closest_within_tolerance():
    # tolerance is a whole-vector Euclidean distance (as used by
    # face_recognition's own compare_faces), not a per-dimension offset.
    # A uniform per-dim offset of `d` across 128 dims has total distance
    # d * sqrt(128), so keep `d` small enough that the total stays inside
    # tolerance.
    centroids = {0: np.zeros(128), 1: np.ones(128) * 5}
    new_face = np.zeros(128) + 0.02  # total distance ~= 0.226

    match = best_match_cluster(new_face, centroids, tolerance=0.6)
    assert match == 0


def test_best_match_cluster_returns_none_if_too_far():
    centroids = {0: np.zeros(128)}
    new_face = np.ones(128) * 10

    match = best_match_cluster(new_face, centroids, tolerance=0.6)
    assert match is None


def test_best_match_cluster_with_no_existing_clusters():
    assert best_match_cluster(np.zeros(128), {}, tolerance=0.6) is None
