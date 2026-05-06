"""
debug_distances.py
------------------
Webcam se ek frame lo aur sabka cosine distance print karo.
Isse pata chalega ki Unknown log ka actual distance kya aa raha hai
taaki thresholds sahi set kar sakein.

Run: python debug_distances.py
"""

import cv2
import pickle
import numpy as np
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine
from face_detect import detect_faces
from preprocess import preprocess_face

embedder = FaceNet()

with open("embeddings.pkl", "rb") as f:
    normal_data = pickle.load(f)
with open("criminal_embeddings.pkl", "rb") as f:
    criminal_data = pickle.load(f)

# Normalize
for p in normal_data:
    normal_data[p] = [e / np.linalg.norm(e) for e in normal_data[p]]
for p in criminal_data:
    criminal_data[p] = [e / np.linalg.norm(e) for e in criminal_data[p]]

def find_top3(embedding, dataset, label):
    results = []
    for person, embeddings in dataset.items():
        for e in embeddings:
            dist = cosine(embedding, e)
            results.append((dist, person))
    results.sort()
    print(f"\n  [{label} TOP 3]")
    for dist, name in results[:3]:
        print(f"    {name:30s}  distance={dist:.4f}")
    return results[0] if results else (float('inf'), None)

cap = cv2.VideoCapture(0)
print("\n📷 Camera khul gayi. Apna chehra dikhao phir SPACE dabao...")
print("   (Jo face detect ho, uska distance print hoga)\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Debug - Press SPACE to capture", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):
        faces = detect_faces(frame)
        if not faces:
            print("❌ Koi face detect nahi hua, dobara try karo")
            continue

        for i, (x, y, w, h) in enumerate(faces):
            face_img = preprocess_face(frame, (x, y, w, h))
            if face_img is None:
                continue

            face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            face_resized = cv2.resize(face_rgb, (160, 160))
            emb = embedder.embeddings(np.expand_dims(face_resized, axis=0))[0]

            print(f"\n{'='*50}")
            print(f"  FACE #{i+1}")
            best_c = find_top3(emb, criminal_data, "CRIMINAL")
            best_n = find_top3(emb, normal_data, "NORMAL")

            print(f"\n  ⭐ Best Criminal: {best_c[1]}  dist={best_c[0]:.4f}")
            print(f"  ⭐ Best Normal:   {best_n[1]}  dist={best_n[0]:.4f}")
            print(f"\n  👉 Agar yeh UNKNOWN hai toh:")
            print(f"     criminal_threshold < {best_c[0]:.2f} rakho")
            print(f"     normal_match       < {best_n[0]:.2f} rakho")
            print(f"     unknown_reject     < {min(best_c[0], best_n[0]):.2f} rakho")
            print(f"{'='*50}")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
