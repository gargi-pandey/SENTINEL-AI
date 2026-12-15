import os
import cv2
import pickle
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet

embedder = FaceNet()
detector = MTCNN()


def build_embeddings(dataset_path):
    embeddings_dict = {}

    for person in sorted(os.listdir(dataset_path)):
        person_path = os.path.join(dataset_path, person)
        if not os.path.isdir(person_path):
            continue

        person_embeddings = []

        print(f"Processing person: {person}")
        count = 0
        limit = 5
        for root, dirs, files in os.walk(person_path):
            if count >= limit: break
            for img_name in sorted(files):
                if count >= limit: break
                if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                    
                img_path = os.path.join(root, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    continue

                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                faces = detector.detect_faces(rgb)

                if len(faces) == 0:
                    continue

                x, y, w, h = faces[0]['box']
                x, y = abs(x), abs(y)
                face = rgb[y:y+h, x:x+w]
                face = cv2.resize(face, (160, 160))
                face = np.expand_dims(face, axis=0)

                embedding = embedder.embeddings(face)
                person_embeddings.append(embedding[0])
                count += 1

        if person_embeddings:
            print(f"  ✅ Added {person} with {len(person_embeddings)} embeddings")
            embeddings_dict[person] = person_embeddings
        else:
            print(f"  ❌ No faces found for {person}")

    return embeddings_dict


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_base = os.path.join(base_dir, "..", "DATASET")
    
    normal_embeddings = build_embeddings(os.path.join(dataset_base, "NORMAL"))
    with open("embeddings.pkl", "wb") as f:
        pickle.dump(normal_embeddings, f)

    criminal_embeddings = build_embeddings(os.path.join(dataset_base, "CRIMINAL"))
    with open("criminal_embeddings.pkl", "wb") as f:
        pickle.dump(criminal_embeddings, f)

    print(f"Saved normal embeddings: {len(normal_embeddings)} people")
    print(f"Saved criminal embeddings: {len(criminal_embeddings)} people")
