import cv2
import pickle
import numpy as np
import os
import time
from mtcnn import MTCNN
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine

# ---------- Configurable Matching ----------
MATCH_METRIC = "cosine"  # options: "cosine", "euclidean"
THRESHOLDS = {
    "criminal": 0.65,
    "suspicious": 1.0,
    "normal_plausible": 0.72,
}
CRIMINAL_NORMAL_MARGIN = 0.12

# ---------- Face Alignment Function ----------
def align_face(img, keypoints):
    left_eye = keypoints['left_eye']
    right_eye = keypoints['right_eye']
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    angle = np.degrees(np.arctan2(dy, dx))
    center = (img.shape[1] // 2, img.shape[0] // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    aligned = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
    return aligned

# ---------- Beep Function for macOS (Change sound here) ----------
def beep_mac():
    # Change the path to any sound you like
    # Options: Basso, Funk, Glass, Hero, Pop, Purr
    os.system('afplay /System/Library/Sounds/Funk.aiff')   # <-- Yahan sound change karein

def compute_distance(a, b, metric="cosine"):
    if metric == "euclidean":
        return float(np.linalg.norm(a - b))
    return float(cosine(a, b))

def distance_to_confidence(distance, max_distance=1.0):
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

def classify_match(best_source, distance, thresholds=None):
    cfg = thresholds or THRESHOLDS
    if best_source == "criminal":
        if distance < cfg["criminal"]:
            return "Criminal"
        if distance <= cfg["suspicious"]:
            return "Suspicious"
    elif best_source == "normal":
        if distance <= cfg["suspicious"]:
            return "Normal"
    return "Unknown"


def resolve_gallery_winner(dist_crim, dist_norm, criminal_name, normal_name, margin, thresholds=None):
    cfg = thresholds or THRESHOLDS
    inf = float("inf")
    plausible = float(cfg.get("normal_plausible", 0.72))

    c_bad = criminal_name is None or not np.isfinite(dist_crim) or dist_crim >= inf
    n_bad = normal_name is None or not np.isfinite(dist_norm) or dist_norm >= inf

    if c_bad and n_bad:
        return None, None, inf
    if c_bad:
        return "normal", normal_name, dist_norm
    if n_bad:
        return "criminal", criminal_name, dist_crim

    if dist_crim + margin < dist_norm:
        return "criminal", criminal_name, dist_crim
    if dist_norm + margin < dist_crim:
        return "normal", normal_name, dist_norm

    if dist_norm <= plausible:
        return "normal", normal_name, dist_norm

    return None, None, float(min(dist_crim, dist_norm))


# ---------- Load Models ----------
detector = MTCNN()
embedder = FaceNet()

# ---------- Load Embeddings ----------
try:
    with open("embeddings.pkl", "rb") as f:
        normal_data = pickle.load(f)
    with open("criminal_embeddings.pkl", "rb") as f:
        criminal_data = pickle.load(f)
    print("✅ Embeddings loaded successfully")
except Exception as e:
    print("❌ Error loading embeddings:", e)
    normal_data = {}
    criminal_data = {}

# ---------- Helper Function ----------
def find_best_match(embedding, dataset):
    best_person = None
    best_dist = float("inf")
    for person, embeddings in dataset.items():
        for e in embeddings:
            dist = compute_distance(embedding, e, metric=MATCH_METRIC)
            if dist < best_dist:
                best_dist = dist
                best_person = person
    return best_person, best_dist

# ---------- Webcam Loop ----------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not opened")
    exit()

print("✅ Camera ready. Press 'q' to quit.")

last_beep_time = 0
BEEP_COOLDOWN = 2  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb)   # returns list with 'box' and 'keypoints'

    current_time = time.time()

    for face in faces:
        x, y, w, h = face['box']
        x, y = max(0, x), max(0, y)

        # Extract face ROI
        face_img = rgb[y:y+h, x:x+w]
        if face_img.size == 0:
            continue

        # ----- APPLY FACE ALIGNMENT using keypoints -----
        if 'keypoints' in face:
            face_img = align_face(face_img, face['keypoints'])
        # else: skip alignment (MTCNN usually provides keypoints)

        # Preprocess for FaceNet
        face_img = cv2.resize(face_img, (160, 160))
        face_img = np.expand_dims(face_img, axis=0)
        emb = embedder.embeddings(face_img)[0]

        # Match with databases
        criminal_name, dist_crim = find_best_match(emb, criminal_data)
        normal_name, dist_norm = find_best_match(emb, normal_data)

        # Decision with configurable threshold classes
        label = "Unknown"
        color = (0, 255, 255)  # Yellow
        confidence = 0.0

        best_source, best_name, best_dist = resolve_gallery_winner(
            dist_crim,
            dist_norm,
            criminal_name,
            normal_name,
            CRIMINAL_NORMAL_MARGIN,
            thresholds=THRESHOLDS,
        )

        if best_source is None:
            label = "Unknown"
        else:
            label = classify_match(best_source, best_dist, thresholds=THRESHOLDS)
        confidence = distance_to_confidence(best_dist, max_distance=THRESHOLDS["suspicious"])

        if best_name is None or label == "Unknown":
            display_name = "Unknown Person"
            label = "Unknown"
            color = (0, 255, 255)  # Yellow
        elif label == "Criminal":
            display_name = best_name
            color = (0, 0, 255)  # Red
            # ----- BEEP with cooldown -----
            if current_time - last_beep_time > BEEP_COOLDOWN:
                beep_mac()
                last_beep_time = current_time
        elif label == "Normal":
            display_name = best_name or "Unknown Person"
            color = (0, 200, 0)
        else:
            display_name = best_name or "Unknown Person"
            color = (0, 165, 255)  # Orange for suspicious

        # Draw box and text
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        text = f"{display_name} | {label} | {confidence:.1f}%"
        cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2)

    cv2.imshow("Face Recognition - Criminal Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()