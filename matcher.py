import pickle
import numpy as np
from scipy.spatial.distance import cosine

# Load embeddings
with open("embeddings.pkl", "rb") as f:
    data = pickle.load(f)

# ---------- Configurable Matching ----------
MATCH_METRIC = "cosine"  # options: "cosine", "euclidean"
THRESHOLDS = {
    "criminal": 0.8,
    "suspicious": 1.0,
}

def compute_distance(a, b, metric="cosine"):
    if metric == "euclidean":
        return float(np.linalg.norm(a - b))
    return float(cosine(a, b))

def distance_to_confidence(distance, max_distance=1.0):
    """
    Map distance to [0, 100].
    Lower distance => higher confidence.
    """
    if max_distance <= 0:
        return 0.0
    confidence = (1.0 - (distance / max_distance)) * 100.0
    return float(np.clip(confidence, 0.0, 100.0))

def classify_distance(distance, thresholds=None):
    cfg = thresholds or THRESHOLDS
    if distance < cfg["criminal"]:
        return "Criminal"
    if distance <= cfg["suspicious"]:
        return "Suspicious"
    return "Unknown"

def recognize_face(test_embedding, metric=MATCH_METRIC, thresholds=None):
    min_dist = float("inf")
    identity = None

    for person in data:
        for emb in data[person]:
            dist = compute_distance(test_embedding, emb, metric=metric)

            if dist < min_dist:
                min_dist = dist
                identity = person

    label = classify_distance(min_dist, thresholds=thresholds)
    confidence = distance_to_confidence(min_dist, max_distance=(thresholds or THRESHOLDS)["suspicious"])

    if identity is None or label == "Unknown":
        return {
            "name": "Unknown Person",
            "label": "Unknown",
            "confidence": confidence,
            "distance": min_dist,
        }

    return {
        "name": identity,
        "label": label,
        "confidence": confidence,
        "distance": min_dist,
    }