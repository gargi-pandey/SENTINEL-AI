import cv2
import pickle
import numpy as np
import os
import time
import json
import warnings
from tensorflow.keras.models import load_model
from face_detect import detect_faces, enhance_frame_for_detection
from preprocess import preprocess_face
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine
from utils.logger import append_log, save_detection_image
from DATABASE.database import get_connection
from DATABASE.model import create_tables
from DATABASE.operations import add_person, save_embedding, find_match

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

_BASE = os.path.dirname(os.path.abspath(__file__))


def _resolve_model_path(filename):
    for rel in (filename, os.path.join("models", filename)):
        path = os.path.join(_BASE, rel)
        if os.path.isfile(path):
            return path
    return None


def _load_optional_model(filename, display_name):
    path = _resolve_model_path(filename)
    if path is None:
        print(
            f"ℹ️ {display_name}: missing {filename} (optional). "
            f"Add next to main.py or under models/ — see {_BASE}"
        )
        return None
    try:
        model = load_model(path)
        print(f"✅ {display_name} loaded")
        return model
    except Exception as e:
        print(f"❌ Error loading {display_name}: {e}")
        return None


# ============================================================
# THRESHOLDS — TUNE THESE TO FIX UNKNOWN DETECTION
# ============================================================
# FaceNet cosine distance: 0.0 = identical, 1.0 = completely different
#
#  < 0.40  → Criminal confirmed  (very tight match)
#  0.40–0.55 → Suspicious (close but not confirmed criminal)
#  < 0.50  → Normal person confirmed
#  >= 0.60 → UNKNOWN — no name given, dataset mein nahi hai
#
THRESHOLDS = {
    "criminal":         0.40,   # Must be THIS close to be flagged Criminal
    "suspicious":       0.55,   # Criminal zone ke baad, suspicious
    "normal_match":     0.50,   # Normal person ka max allowed distance
    "unknown_reject":   0.60,   # Isse bada distance = Unknown (koi naam nahi)
    "normal_plausible": 0.50,
}
CRIMINAL_NORMAL_MARGIN = 0.10

# ---------- Load FaceNet embedder ----------
embedder = FaceNet()

# ---------- Load embeddings ----------
try:
    with open("embeddings.pkl", "rb") as f:
        normal_data = pickle.load(f)
    with open("criminal_embeddings.pkl", "rb") as f:
        criminal_data = pickle.load(f)
    print("✅ Embeddings loaded")
except Exception as e:
    print("❌ Error loading embeddings:", e)
    normal_data = {}
    criminal_data = {}

# Normalize all embeddings
for person in normal_data:
    normal_data[person] = [e / np.linalg.norm(e) for e in normal_data[person]]

for person in criminal_data:
    criminal_data[person] = [e / np.linalg.norm(e) for e in criminal_data[person]]

# ---------- Load criminal metadata ----------
try:
    with open("data/criminals.json", "r", encoding="utf-8") as f:
        criminal_metadata = json.load(f)
    print("✅ Criminal metadata loaded")
except Exception as e:
    print("❌ Error loading criminal metadata:", e)
    criminal_metadata = {}

# ---------- Load optional CNN heads ----------
MASK_INPUT_SIZE = (128, 128)
SPOOF_INPUT_SIZE = (128, 128)
mask_model = _load_optional_model("mask_detector.h5", "Mask model")
spoof_model = _load_optional_model("anti_spoof_model.h5", "Anti-spoof model")


def find_best_match(embedding, dataset):
    best_person = None
    best_dist = float("inf")
    for person, embeddings in dataset.items():
        for e in embeddings:
            dist = cosine(embedding, e)
            if dist < best_dist:
                best_dist = dist
                best_person = person
    return best_person, best_dist


def classify_match(best_source, distance, best_name, thresholds=None):
    """
    Returns (label, name, color, record_text)

    LOGIC:
    - Criminal dataset mein hai aur distance < criminal threshold → Criminal
    - Criminal dataset mein hai aur distance < suspicious threshold → Suspicious
    - Normal dataset mein hai aur distance < normal_match threshold → Normal
    - Koi bhi condition satisfy nahi → Unknown (naam nahi dena)
    """
    cfg = thresholds or THRESHOLDS
    UNKNOWN = ("Unknown", "Unknown Person", (0, 255, 255), "No Record Found")

    if best_source is None or best_name is None:
        return UNKNOWN

    if best_source == "criminal":
        if distance < cfg["criminal"]:
            return "Criminal", best_name, (0, 0, 255), None   # record_text baad mein set hoga
        if distance < cfg["suspicious"]:
            return "Suspicious", best_name, (0, 165, 255), "Flagged: Suspicious Match"
        # criminal dataset mein hai lekin distance bahut zyada → Unknown
        return UNKNOWN

    if best_source == "normal":
        if distance < cfg["normal_match"]:
            return "Normal", best_name, (0, 200, 0), "Verified: Normal Database"
        # normal dataset mein hai lekin distance bahut zyada → Unknown
        return UNKNOWN

    return UNKNOWN


def resolve_gallery_winner(dist_crim, dist_norm, criminal_name, normal_name, margin, thresholds=None):
    """
    Decide karo kaun sa gallery winner hai.
    IMPORTANT: agar dono distances bahut zyada hain → (None, None, inf) return karo
    """
    cfg = thresholds or THRESHOLDS
    UNKNOWN_REJECT = float(cfg.get("unknown_reject", 0.60))

    c_bad = criminal_name is None or not np.isfinite(dist_crim)
    n_bad = normal_name is None or not np.isfinite(dist_norm)

    if c_bad and n_bad:
        return None, None, float("inf")

    if c_bad:
        # Sirf normal available
        if dist_norm >= UNKNOWN_REJECT:
            return None, None, dist_norm   # Itna door → Unknown
        return "normal", normal_name, dist_norm

    if n_bad:
        # Sirf criminal available
        if dist_crim >= float(cfg["suspicious"]):
            return None, None, dist_crim   # Itna door → Unknown
        return "criminal", criminal_name, dist_crim

    # Dono available — criminal ko priority do agar clearly closer hai
    if dist_crim + margin < dist_norm:
        # Criminal clearly closer
        if dist_crim >= float(cfg["suspicious"]):
            return None, None, dist_crim   # Still too far
        return "criminal", criminal_name, dist_crim

    if dist_norm + margin < dist_crim:
        # Normal clearly closer
        if dist_norm >= UNKNOWN_REJECT:
            return None, None, dist_norm   # Still too far
        return "normal", normal_name, dist_norm

    # Dono similar distance — normal_plausible check karo
    plausible = float(cfg.get("normal_plausible", 0.50))
    if dist_norm <= plausible:
        return "normal", normal_name, dist_norm

    if dist_crim < float(cfg["suspicious"]):
        return "criminal", criminal_name, dist_crim

    # Koi bhi confident nahi → Unknown
    return None, None, float(min(dist_crim, dist_norm))


def distance_to_confidence(distance, max_distance=1.0):
    """FaceNet-tuned confidence score"""
    if distance <= 0.3:
        return min(99.0, 95 + (0.3 - distance) * 50)
    elif distance <= 0.5:
        return 80 + (0.5 - distance) * 75
    elif distance <= 0.7:
        return 60 + (0.7 - distance) * 100
    else:
        return max(0, 50 - (distance - 0.7) * 100)


def beep_mac():
    os.system("afplay /System/Library/Sounds/Glass.aiff")


def classify_mask(face_bgr):
    if mask_model is None or face_bgr is None or face_bgr.size == 0:
        return "Mask N/A", (180, 180, 180)

    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_input = cv2.resize(face_rgb, MASK_INPUT_SIZE).astype("float32") / 255.0
    face_input = np.expand_dims(face_input, axis=0)

    pred = mask_model.predict(face_input, verbose=0)
    if pred.ndim == 2 and pred.shape[1] == 2:
        mask_prob = float(pred[0][0])
        no_mask_prob = float(pred[0][1])
    else:
        no_mask_prob = float(np.clip(np.squeeze(pred), 0.0, 1.0))
        mask_prob = 1.0 - no_mask_prob

    if mask_prob >= no_mask_prob:
        return "Mask 😷", (255, 0, 0)
    return "No Mask 😐", (0, 140, 255)


def is_real_face(face_bgr):
    if face_bgr is None or face_bgr.size == 0:
        return False, 0.0

    if spoof_model is not None:
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        face_input = cv2.resize(face_rgb, SPOOF_INPUT_SIZE).astype("float32") / 255.0
        face_input = np.expand_dims(face_input, axis=0)
        pred = spoof_model.predict(face_input, verbose=0)
        pred = np.squeeze(pred)

        if np.ndim(pred) == 0:
            real_prob = float(np.clip(pred, 0.0, 1.0))
        else:
            real_prob = float(pred[1] if pred.shape[0] >= 2 else pred[0])
            real_prob = float(np.clip(real_prob, 0.0, 1.0))

        return real_prob >= 0.5, real_prob

    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, SPOOF_INPUT_SIZE)

    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = hist.flatten() / hist.sum()
    entropy = -np.sum(hist[hist > 0] * np.log2(hist[hist > 0]))

    lap_score = float(np.clip((lap_var - 2.0) / 100.0, 0.0, 1.0))
    entropy_score = float(np.clip((entropy - 2.0) / 6.0, 0.0, 1.0))
    min_quality = min(lap_score, entropy_score)
    real_score = max(lap_score * 0.6 + entropy_score * 0.4, min_quality * 0.5)
    real_score = float(np.clip(real_score, 0.0, 1.0))

    return real_score >= 0.05, real_score


def scale_faces(faces, scale_x, scale_y):
    scaled = []
    for (x, y, w, h) in faces:
        sx = int(x * scale_x)
        sy = int(y * scale_y)
        sw = int(w * scale_x)
        sh = int(h * scale_y)
        if sw > 0 and sh > 0:
            scaled.append((sx, sy, sw, sh))
    return scaled


def box_iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = aw * ah
    area_b = bw * bh
    union = max(area_a + area_b - inter_area, 1e-6)
    return inter_area / union


def get_cached_aux(prev_results, curr_box, iou_threshold=0.35):
    best = None
    best_iou = 0.0
    for item in prev_results:
        iou = box_iou(item["box"], curr_box)
        if iou > best_iou:
            best_iou = iou
            best = item
    if best is not None and best_iou >= iou_threshold:
        return best
    return None


def open_camera():
    candidates = [
        (0, cv2.CAP_AVFOUNDATION),
        (1, cv2.CAP_AVFOUNDATION),
        (0, cv2.CAP_ANY),
        (1, cv2.CAP_ANY),
    ]

    for index, backend in candidates:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ok, _ = cap.read()
        if ok:
            print(f"✅ Camera opened (index={index}, backend={backend})")
            return cap
        cap.release()

    print("❌ Could not access camera.")
    print("➡️ On macOS: System Settings > Privacy & Security > Camera > allow Terminal/Cursor.")
    return None


def start_camera():
    cap = open_camera()
    if cap is None:
        return

    frame_count = 0
    faces = []
    tracked_results = []
    last_beep_time = 0
    last_log_time = 0
    BEEP_COOLDOWN = 2
    LOG_COOLDOWN = 2
    PROCESS_EVERY_N_FRAMES = 2
    AUX_EVERY_N_FRAMES = 4
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        frame_count += 1
        should_process = frame_count % PROCESS_EVERY_N_FRAMES == 0

        try:
            if should_process:
                prev_tracked_results = tracked_results
                detected_small = detect_faces(frame)
                faces = detected_small
                tracked_results = []
                run_aux = frame_count % AUX_EVERY_N_FRAMES == 0

            current_time = time.time()
            dt = max(current_time - prev_time, 1e-6)
            fps = 1.0 / dt
            prev_time = current_time

            if should_process:
                for (x, y, w, h) in faces:
                    face_img = preprocess_face(frame, (x, y, w, h))
                    if face_img is None:
                        continue

                    cached_aux = get_cached_aux(prev_tracked_results, (x, y, w, h))

                    if run_aux or cached_aux is None:
                        is_real, real_score = is_real_face(face_img)
                        mask_text, mask_color = classify_mask(face_img)
                    else:
                        is_real = bool(cached_aux.get("is_real", True))
                        real_score = float(cached_aux.get("liveness_score", 1.0))
                        mask_text = cached_aux.get("mask_text", "Mask N/A")
                        mask_color = cached_aux.get("mask_color", (180, 180, 180))

                    if not is_real:
                        tracked_results.append({
                            "box": (x, y, w, h),
                            "name": "Unknown Person",
                            "label": "Spoof",
                            "confidence": 0.0,
                            "color": (0, 0, 255),
                            "record_text": f"Liveness: {real_score * 100:.1f}% real",
                            "mask_text": "Mask N/A",
                            "mask_color": (180, 180, 180),
                            "spoof_attack": True,
                            "is_real": False,
                            "liveness_score": real_score,
                        })
                        continue

                    # ---- Embedding ----
                    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                    face_resized = cv2.resize(face_rgb, (160, 160))
                    face_input = np.expand_dims(face_resized, axis=0)
                    emb = embedder.embeddings(face_input)[0]

                    # ---- Match against both galleries ----
                    criminal_name, dist_crim = find_best_match(emb, criminal_data)
                    normal_name, dist_norm = find_best_match(emb, normal_data)

                    # ---- Resolve winner (with strict Unknown rejection) ----
                    best_source, best_name, best_dist = resolve_gallery_winner(
                        dist_crim, dist_norm,
                        criminal_name, normal_name,
                        CRIMINAL_NORMAL_MARGIN,
                        thresholds=THRESHOLDS,
                    )

                    # ---- Classify (FIXED: naam tabhi do jab confident ho) ----
                    label, name, color, record_text = classify_match(
                        best_source, best_dist, best_name, thresholds=THRESHOLDS
                    )

                    confidence = distance_to_confidence(best_dist)

                    # ---- Criminal-specific: beep + log + metadata ----
                    if label == "Criminal":
                        person_meta = criminal_metadata.get(name, {})
                        crime = person_meta.get("crime", "Unknown Crime")
                        status = person_meta.get("status", "Unknown Status")
                        record_text = f"Crime: {crime} | Status: {status}"

                        if current_time - last_beep_time > BEEP_COOLDOWN:
                            beep_mac()
                            last_beep_time = current_time
                        if current_time - last_log_time > LOG_COOLDOWN:
                            image_path = save_detection_image(face_img, name)
                            if image_path:
                                append_log(name, label, confidence, image_path)
                            last_log_time = current_time

                    tracked_results.append({
                        "box": (x, y, w, h),
                        "name": name,
                        "label": label,
                        "confidence": confidence,
                        "color": color,
                        "record_text": record_text,
                        "mask_text": mask_text,
                        "mask_color": mask_color,
                        "spoof_attack": False,
                        "is_real": True,
                        "liveness_score": real_score,
                    })

            # ---- Draw results ----
            for result in tracked_results:
                x, y, w, h = result["box"]
                name = result["name"]
                label = result["label"]
                confidence = result["confidence"]
                color = result["color"]
                record_text = result["record_text"]
                mask_text = result["mask_text"]
                mask_color = result["mask_color"]
                spoof_attack = result["spoof_attack"]

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{name} | {label} | {confidence:.1f}%",
                            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                cv2.putText(frame, mask_text,
                            (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mask_color, 2)
                if record_text:
                    cv2.putText(frame, record_text,
                                (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
                if spoof_attack:
                    cv2.putText(frame, "SPOOF ATTACK",
                                (x, y + h + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                if label == "Criminal":
                    cv2.putText(frame, "WARNING: CRIMINAL DETECTED",
                                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.putText(frame, f"FPS: {fps:.1f}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Face Recognition - Criminal Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        except Exception as e:
            print(f"Error in processing frame: {e}")
            continue

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        start_camera()
    except KeyboardInterrupt:
        print("Program interrupted by user.")
    except Exception as e:
        print(f"Unexpected error: {e}")