from flask import Flask, Response, jsonify, render_template, request, send_file, session, redirect, url_for
from flask_cors import CORS
import pickle, numpy as np, os, time, json, warnings, threading, sqlite3, psutil, glob
from datetime import datetime
from collections import Counter, defaultdict
from scipy.spatial.distance import cosine
from dotenv import load_dotenv

# Optional imports - may not be available on Vercel
try:
    import cv2
except ImportError:
    cv2 = None

try:
    from mtcnn import MTCNN
except ImportError:
    MTCNN = None

try:
    from keras_facenet import FaceNet
except ImportError:
    FaceNet = None

load_dotenv()
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'sentinel-dev-secret-change-me')
CORS(app)

# Register auth blueprint
from auth import auth_bp, login_required
app.register_blueprint(auth_bp)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "face.db")

# ============================================================
# Detection Storage (SQLite-backed)
# ============================================================
def init_detection_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT, label TEXT, confidence REAL, distance REAL,
        matched_db TEXT, crime TEXT, node TEXT,
        timestamp TEXT, date TEXT, hour INTEGER,
        false_positive INTEGER DEFAULT 0,
        image_path TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.commit(); conn.close()

init_detection_db()

def save_detection(det):
    now = datetime.now()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""INSERT INTO detections (name,label,confidence,distance,matched_db,crime,node,timestamp,date,hour,image_path)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (det.get("name"), det.get("label"), det.get("confidence",0), det.get("distance",0),
         det.get("matched_db",""), det.get("crime",""), det.get("node","CAM_01"),
         now.strftime("%H:%M:%S"), now.strftime("%Y-%m-%d"), now.hour, det.get("image_path","")))
    conn.commit(); conn.close()

def get_detections(limit=50, label=None, name=None, date_from=None, date_to=None):
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
    q = "SELECT * FROM detections WHERE false_positive=0"
    params = []
    if label: q += " AND label=?"; params.append(label)
    if name: q += " AND name LIKE ?"; params.append(f"%{name}%")
    if date_from: q += " AND date>=?"; params.append(date_from)
    if date_to: q += " AND date<=?"; params.append(date_to)
    q += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(q, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]

# ============================================================
# Models & Data
# ============================================================
embedder = FaceNet() if FaceNet else None
mtcnn_detector = MTCNN() if MTCNN else None
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml') if cv2 else None

def load_embeddings():
    nd, cd = {}, {}
    try:
        with open(os.path.join(BASE_DIR, "embeddings.pkl"), "rb") as f: nd = pickle.load(f)
    except: pass
    try:
        with open(os.path.join(BASE_DIR, "criminal_embeddings.pkl"), "rb") as f: cd = pickle.load(f)
    except: pass
    return nd, cd

normal_data, criminal_data = load_embeddings()
criminal_metadata = {}
meta_path = os.path.join(BASE_DIR, "data", "criminals.json")
if os.path.exists(meta_path):
    with open(meta_path) as f: criminal_metadata = json.load(f)

# ============================================================
# Camera Management
# ============================================================
camera = None; camera_active = False; camera_lock = threading.Lock()
server_start_time = time.time()
fps_counter = {"frames": 0, "last_time": time.time(), "current_fps": 0.0}
detection_count_session = 0

def open_camera():
    candidates = [(0, cv2.CAP_AVFOUNDATION),(1, cv2.CAP_AVFOUNDATION),(0, cv2.CAP_ANY),(1, cv2.CAP_ANY)]
    for idx, backend in candidates:
        try:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened(): cap.release(); continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            ok, _ = cap.read()
            if ok: print(f"✅ Camera opened (index={idx})"); return cap
            cap.release()
        except: continue
    return None

def release_camera():
    global camera, camera_active
    with camera_lock:
        if camera and camera.isOpened(): camera.release()
        camera = None; camera_active = False

def find_best_match(emb, dataset):
    best, dist = None, float('inf')
    for person, embs in dataset.items():
        for e in embs:
            d = cosine(emb, e)
            if d < dist: dist, best = d, person
    return best, dist

def check_liveness(face_img):
    """
    Basic Anti-Spoofing: Laplacian variance check for blurriness/screen texture.
    Real anti-spoofing would require a dedicated CNN, but this provides a baseline.
    """
    try:
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        score = cv2.Laplacian(gray, cv2.CV_64F).var()
        return score > 20.0 # Lowered to 20 to prevent false spoofs during motion
    except:
        return True

def check_mask(face_img):
    """
    Heuristic to detect masks: analyze the lower half of the face for color uniformity 
    and lack of facial features (like lips/nose).
    """
    try:
        h, w, _ = face_img.shape
        lower_face = face_img[int(h*0.6):h, :]
        hsv = cv2.cvtColor(lower_face, cv2.COLOR_BGR2HSV)
        # Skin color range in HSV
        lower_skin = np.array([0, 10, 60], dtype=np.uint8) # Wider range
        upper_skin = np.array([25, 255, 255], dtype=np.uint8)
        mask_skin = cv2.inRange(hsv, lower_skin, upper_skin)
        skin_ratio = cv2.countNonZero(mask_skin) / (lower_face.shape[0] * lower_face.shape[1])
        return skin_ratio < 0.45 # Increased threshold to 45% for better detection
    except:
        return False

def distance_to_confidence(d):
    if d <= 0.3: return min(99.0, 95 + (0.3 - d) * 50)
    elif d <= 0.5: return 80 + (0.5 - d) * 75
    elif d <= 0.7: return 60 + (0.7 - d) * 100
    else: return max(0, 50 - (d - 0.7) * 100)

def generate_frames():
    global camera, camera_active, detection_count_session
    while camera_active:
        with camera_lock:
            if camera is None:
                print("[ERROR] Camera object is None!", flush=True)
                break
            if not camera.isOpened():
                print("[ERROR] Camera is not opened!", flush=True)
                break
            ret, frame = camera.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera!", flush=True)
            time.sleep(0.03)
            continue

        try:
            frame = cv2.resize(frame, (640, 480))
        except Exception as e:
            print(f"[ERROR] Exception during resize: {e}", flush=True)
            continue
        fps_counter["frames"] += 1
        elapsed = time.time() - fps_counter["last_time"]
        if elapsed >= 1.0:
            fps_counter["current_fps"] = fps_counter["frames"] / elapsed
            fps_counter["frames"] = 0; fps_counter["last_time"] = time.time()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 8) # Increased to 8 for stability
        for (x, y, w, h) in faces:
            try:
                face = cv2.resize(frame[y:y+h, x:x+w], (160, 160))
                emb = embedder.embeddings(np.expand_dims(face, 0))[0]
                emb = emb / (np.linalg.norm(emb) + 1e-10)
            except: continue
            cn, cd_ = find_best_match(emb, criminal_data)
            nn, nd_ = find_best_match(emb, normal_data)
            
            # Thresholds for FaceNet (Cosine Distance)
            CRIMINAL_THRESHOLD = 0.40
            NORMAL_THRESHOLD = 0.58

            # PRIORITY LOGIC: Check Normal match first to avoid false criminal alerts
            if nd_ < NORMAL_THRESHOLD:
                name, label, color = nn, "Normal", (0,255,0)
                dist, mdb = nd_, "normal"
            elif cd_ < CRIMINAL_THRESHOLD:
                name, label, color = cn, "Criminal", (0,0,255)
                dist, mdb = cd_, "criminal"
            else:
                name, label, color = "Unknown Person", "Unknown", (128,128,128)
                dist, mdb = min(cd_, nd_), "unknown"
            
            conf = distance_to_confidence(dist)
            print(f"DEBUG: Best Match={name} | Dist={dist:.4f} | Label={label} | Conf={conf:.1f}%", flush=True)

            is_spoof = not check_liveness(face)
            is_masked = check_mask(face)
            mask_text = "[MASKED]" if is_masked else "[UNMASKED]"
            crime_info = criminal_metadata.get(name, {}).get("crime", "") if label == "Criminal" else ""
            
            # Label as 'SPOOF' if liveness check fails
            if is_spoof:
                label = "SPOOF"
                name = "FRAUDULENT_ATTEMPT"
                mask_text = "[N/A]"
            else:
                label = f"{label} {mask_text}"

            # Save face crop
            img_path = ""
            try:
                os.makedirs(os.path.join(BASE_DIR, "detections"), exist_ok=True)
                fname = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{name.replace(' ','_')}.jpg"
                img_path = os.path.join("detections", fname)
                cv2.imwrite(os.path.join(BASE_DIR, img_path), frame[y:y+h, x:x+w])
            except: pass

            det = {"name": name, "label": label, "confidence": round(conf,1), "distance": round(dist,4),
                   "matched_db": mdb, "crime": crime_info, "node": "CAM_01", "image_path": img_path, "is_spoof": is_spoof, "is_masked": is_masked}
            save_detection(det)
            detection_count_session += 1

            cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
            cv2.putText(frame, f"{name} | {label} | {conf:.0f}%", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        _, buf = cv2.imencode('.jpg', frame)
        yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n'

# ============================================================
# Routes — Core
# ============================================================
@app.route('/')
def index():
    """Redirect to dashboard or return health check JSON if requested"""
    if request.headers.get('Accept') == 'application/json':
        return jsonify({
            "status": "running",
            "app": "SENTINEL AI - Face Recognition System",
            "version": "1.0.0",
            "endpoints": {
                "health": "/api/health",
                "login": "/auth/login",
                "signup": "/auth/signup",
                "dashboard": "/dashboard"
            }
        })
    return redirect(url_for('home'))

@app.route('/dashboard')
@login_required
def home(): return render_template("index.html")

@app.route('/video_feed')
def video_feed():
    if not camera_active:
        blank = np.zeros((480,640,3), dtype=np.uint8)
        cv2.putText(blank, "CAMERA OFF", (180,250), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (80,80,80), 2)
        _, buf = cv2.imencode('.jpg', blank)
        return Response(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+buf.tobytes()+b'\r\n',
                        mimetype='multipart/x-mixed-replace; boundary=frame')
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# ============================================================
# Routes — Camera Control
# ============================================================
@app.route('/api/camera/start', methods=['POST'])
def start_camera_route():
    global camera, camera_active
    with camera_lock:
        if camera_active and camera and camera.isOpened():
            return jsonify({"status": "already_running", "ok": True})
        cam = open_camera()
        if cam is None:
            return jsonify({"status":"failed","ok":False,"error":"Could not open camera. Check System Settings > Privacy > Camera permissions."}), 500
        camera = cam; camera_active = True
    return jsonify({"status": "started", "ok": True})

@app.route('/api/camera/stop', methods=['POST'])
def stop_camera_route():
    release_camera()
    return jsonify({"status": "stopped", "ok": True})

@app.route('/api/camera/status')
def camera_status():
    return jsonify({"active": camera_active})

# ============================================================
# Routes — Stats & Detections
# ============================================================
@app.route('/api/stats')
def stats():
    conn = sqlite3.connect(DB_PATH)
    total = conn.execute("SELECT COUNT(*) FROM detections WHERE false_positive=0").fetchone()[0]
    conn.close()
    return jsonify({"total": total, "criminals": len(criminal_data), "normal": len(normal_data), "camera_active": camera_active})

@app.route('/detections')
def detections():
    return jsonify(get_detections(limit=50))

@app.route('/api/search', methods=['GET'])
def search_detections():
    return jsonify(get_detections(
        limit=int(request.args.get('limit', 100)),
        label=request.args.get('label'),
        name=request.args.get('name'),
        date_from=request.args.get('date_from'),
        date_to=request.args.get('date_to'),
    ))

# ============================================================
# Routes — Person Profile & Sightings
# ============================================================
@app.route('/api/person/<name>')
def person_profile(name):
    profile = {"name": name, "type": "unknown", "crime": "", "status": "", "age": ""}
    if name in criminal_data:
        profile["type"] = "criminal"
        meta = criminal_metadata.get(name, {})
        profile.update({"crime": meta.get("crime","Unknown"), "status": meta.get("status","Unknown"), "age": meta.get("age","")})
    elif name in normal_data:
        profile["type"] = "normal"
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
    sightings = conn.execute("SELECT * FROM detections WHERE name=? AND false_positive=0 ORDER BY id DESC LIMIT 50", (name,)).fetchall()
    profile["sightings"] = [dict(s) for s in sightings]
    profile["total_sightings"] = conn.execute("SELECT COUNT(*) FROM detections WHERE name=? AND false_positive=0", (name,)).fetchone()[0]
    profile["last_seen"] = dict(sightings[0]) if sightings else None
    # Get stored images
    imgs = []
    det_dir = os.path.join(BASE_DIR, "detections")
    if os.path.isdir(det_dir):
        safe = name.replace(" ", "_")
        imgs = sorted([f for f in os.listdir(det_dir) if safe in f], reverse=True)[:8]
    profile["images"] = imgs
    conn.close()
    return jsonify(profile)

@app.route('/api/person/<name>/sightings')
def person_sightings(name):
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM detections WHERE name=? AND false_positive=0 ORDER BY id DESC", (name,)).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route('/detections/<path:filename>')
def serve_detection_image(filename):
    return send_file(os.path.join(BASE_DIR, "detections", filename))

@app.route('/api/profile_image/<name>')
def get_profile_image(name):
    # Search for an original registered image in DATASET folders
    safe_name = name.strip()
    paths = glob.glob(os.path.join(os.path.dirname(BASE_DIR), "DATASET", "CRIMINAL", safe_name, "*.*"))
    if not paths:
        paths = glob.glob(os.path.join(os.path.dirname(BASE_DIR), "DATASET", "NORMAL", safe_name, "*.*"))
    
    if paths:
        # Return the first image found
        return send_file(paths[0])
    return jsonify({"error": "No image found"}), 404


# ============================================================
# Routes — False Positive
# ============================================================
@app.route('/api/detection/<int:det_id>/false_positive', methods=['POST'])
def mark_false_positive(det_id):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE detections SET false_positive=1 WHERE id=?", (det_id,))
    conn.commit(); conn.close()
    return jsonify({"ok": True})

# ============================================================
# Routes — Upload Offline Processing
# ============================================================
@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"ok": False, "error": "No file part"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"ok": False, "error": "No selected file"}), 400
    
    os.makedirs(os.path.join(BASE_DIR, "uploads"), exist_ok=True)
    filepath = os.path.join(BASE_DIR, "uploads", file.filename)
    file.save(filepath)

    found_faces = []
    
    # Process Image
    if file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        frame = cv2.imread(filepath)
        if frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Use MTCNN for better accuracy in offline analysis
            if mtcnn_detector:
                faces = mtcnn_detector.detect_faces(rgb)
                detected_boxes = [f['box'] for f in faces]
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 3)
                detected_boxes = faces

            for box in detected_boxes:
                try:
                    x, y, w, h = box
                    x, y = abs(x), abs(y)
                    face = cv2.resize(frame[y:y+h, x:x+w], (160, 160))
                    emb = embedder.embeddings(np.expand_dims(face, 0))[0]
                    emb = emb / (np.linalg.norm(emb) + 1e-10)
                    
                    cn, cd_ = find_best_match(emb, criminal_data)
                    nn, nd_ = find_best_match(emb, normal_data)
                    
                    CRIMINAL_THRESHOLD = 0.40
                    NORMAL_THRESHOLD = 0.58

                    if nd_ < NORMAL_THRESHOLD:
                        name, label, color = nn, "Normal", (0,255,0)
                        dist, mdb = nd_, "normal"
                    elif cd_ < CRIMINAL_THRESHOLD:
                        name, label, color = cn, "Criminal", (0,0,255)
                        dist, mdb = cd_, "criminal"
                    else:
                        name, label, color = "Unknown Person", "Unknown", (128,128,128)
                        dist, mdb = min(cd_, nd_), "unknown"
                    
                    print(f"UPLOAD DEBUG: Name={name} | Dist={dist:.4f}", flush=True)
                        
                    conf = distance_to_confidence(dist)
                    is_spoof = not check_liveness(face)
                    is_masked = check_mask(face)
                    mask_text = "[MASKED]" if is_masked else "[UNMASKED]"
                    crime_info = criminal_metadata.get(name, {}).get("crime", "") if label == "Criminal" else ""
                    
                    if is_spoof:
                        label = "SPOOF"
                        name = "FRAUDULENT_ATTEMPT"
                        mask_text = "[N/A]"
                    else:
                        label = f"{label} {mask_text}"
                    
                    # Save crop
                    os.makedirs(os.path.join(BASE_DIR, "detections"), exist_ok=True)
                    fname = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{name.replace(' ','_')}_upload.jpg"
                    img_path = os.path.join("detections", fname)
                    cv2.imwrite(os.path.join(BASE_DIR, img_path), frame[y:y+h, x:x+w])
                    
                    det = {"name": name, "label": label, "confidence": round(conf,1), "distance": round(dist,4),
                           "matched_db": mdb, "crime": crime_info, "node": "UPLOAD", "image_path": img_path, "is_spoof": is_spoof, "is_masked": is_masked}
                    save_detection(det)
                    found_faces.append(det)
                except: continue
        os.remove(filepath)
        return jsonify({"ok": True, "detections": found_faces})

    # Basic Video processing (process 1 frame per second)
    elif file.filename.lower().endswith(('.mp4', '.avi', '.mov')):
        cap = cv2.VideoCapture(filepath)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            frame_count += 1
            if frame_count % int(fps) != 0: continue # Process 1 frame per second
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if mtcnn_detector:
                faces = mtcnn_detector.detect_faces(rgb)
                detected_boxes = [f['box'] for f in faces]
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 3)
                detected_boxes = faces

            for box in detected_boxes:
                try:
                    x, y, w, h = box
                    x, y = abs(x), abs(y)
                    face = cv2.resize(frame[y:y+h, x:x+w], (160, 160))
                    emb = embedder.embeddings(np.expand_dims(face, 0))[0]
                    emb = emb / (np.linalg.norm(emb) + 1e-10)
                    
                    cn, cd_ = find_best_match(emb, criminal_data)
                    nn, nd_ = find_best_match(emb, normal_data)
                    
                    CRIMINAL_THRESHOLD = 0.40
                    NORMAL_THRESHOLD = 0.58

                    if nd_ < NORMAL_THRESHOLD:
                        name, label = nn, "Normal"
                        dist, mdb = nd_, "normal"
                    elif cd_ < CRIMINAL_THRESHOLD:
                        name, label = cn, "Criminal"
                        dist, mdb = cd_, "criminal"
                    else:
                        name, label = "Unknown Person", "Unknown"
                        dist, mdb = min(cd_, nd_), "unknown"
                    
                    print(f"VIDEO DEBUG: Name={name} | Dist={dist:.4f}", flush=True)

                        
                    # To avoid spam, only record if we haven't seen this person in this video yet
                    if not any(f['name'] == name for f in found_faces):
                        conf = distance_to_confidence(dist)
                        crime_info = criminal_metadata.get(name, {}).get("crime", "") if label == "Criminal" else ""
                        
                        os.makedirs(os.path.join(BASE_DIR, "detections"), exist_ok=True)
                        fname = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{name.replace(' ','_')}_vid.jpg"
                        img_path = os.path.join("detections", fname)
                        cv2.imwrite(os.path.join(BASE_DIR, img_path), frame[y:y+h, x:x+w])
                        
                        det = {"name": name, "label": label, "confidence": round(conf,1), "distance": round(dist,4),
                               "matched_db": mdb, "crime": crime_info, "node": "VIDEO_UPLOAD", "image_path": img_path}
                        save_detection(det)
                        found_faces.append(det)
                except: continue
        cap.release()
        os.remove(filepath)
        return jsonify({"ok": True, "detections": found_faces})

    os.remove(filepath)
    return jsonify({"ok": False, "error": "Unsupported file format"}), 400

# ============================================================
# Routes — Analytics
# ============================================================
@app.route('/api/analytics/timeline')
def analytics_timeline():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT hour, COUNT(*) as count FROM detections WHERE false_positive=0 GROUP BY hour ORDER BY hour").fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route('/api/analytics/breakdown')
def analytics_breakdown():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT label, COUNT(*) as count FROM detections WHERE false_positive=0 GROUP BY label").fetchall()
    conn.close()
    return jsonify([{"label": r[0], "count": r[1]} for r in rows])

@app.route('/api/analytics/repeat_offenders')
def analytics_repeat():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT name, label, COUNT(*) as count FROM detections WHERE false_positive=0 AND name!='Unknown Person' GROUP BY name HAVING count>1 ORDER BY count DESC LIMIT 20").fetchall()
    conn.close()
    return jsonify([{"name":r[0],"label":r[1],"count":r[2]} for r in rows])

@app.route('/api/analytics/daily')
def analytics_daily():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT date, COUNT(*) as count FROM detections WHERE false_positive=0 GROUP BY date ORDER BY date DESC LIMIT 30").fetchall()
    conn.close()
    return jsonify([{"date":r[0],"count":r[1]} for r in rows])

# ============================================================
# Routes — System Health
# ============================================================
@app.route('/api/health')
def health():
    uptime = int(time.time() - server_start_time)
    h, m, s = uptime//3600, (uptime%3600)//60, uptime%60
    mem = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024 if 'psutil' in dir() else 0
    return jsonify({
        "uptime": f"{h:02d}:{m:02d}:{s:02d}",
        "uptime_seconds": uptime,
        "fps": round(fps_counter["current_fps"], 1),
        "camera_active": camera_active,
        "memory_mb": round(mem, 1),
        "model_loaded": True,
        "criminal_profiles": len(criminal_data),
        "normal_profiles": len(normal_data),
        "detections_session": detection_count_session,
    })

# ============================================================
# Routes — DB Views
# ============================================================
@app.route('/api/criminal_db')
def criminal_db():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT name FROM persons WHERE type='criminal'").fetchall()
    conn.close()
    result = []
    for (name,) in rows:
        meta = criminal_metadata.get(name, {})
        result.append({'name': name, 'crime': meta.get('crime','Unknown'), 'status': meta.get('status','Unknown'), 'age': meta.get('age','')})
    return jsonify(result)

@app.route('/api/normal_db')
def normal_db_route():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT name FROM persons WHERE type='normal'").fetchall()
    conn.close()
    return jsonify([{'name': r[0]} for r in rows])

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True, threaded=True)
