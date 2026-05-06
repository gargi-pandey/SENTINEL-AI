import os
import face_recognition
from DATABASE.model import create_tables
from DATABASE.operations import add_person, save_embedding, get_person_by_name

DATASET_PATH = "DATASET"

def get_face_embedding(image_path):
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)
    if not encodings:
        print(f"  ⚠️  No face found: {image_path}")
        return None
    return encodings[0]

def populate():
    create_tables()

    for person_type in ["criminal", "normal"]:
        type_path = os.path.join(DATASET_PATH, person_type)
        if not os.path.exists(type_path):
            print(f"⚠️  Folder not found: {type_path}")
            continue

        for person_name in os.listdir(type_path):
            person_folder = os.path.join(type_path, person_name)
            if not os.path.isdir(person_folder):
                continue

            print(f"\n👤 Processing: {person_name} ({person_type})")

            person_id = add_person(person_name, person_type)
            if person_id is None:
                person = get_person_by_name(person_name)
                if person:
                    person_id = person["id"]
                else:
                    continue

            for img_file in os.listdir(person_folder):
                if not img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img_path = os.path.join(person_folder, img_file)
                embedding = get_face_embedding(img_path)
                if embedding is not None:
                    save_embedding(person_id, embedding)
                    print(f"  ✅ Saved: {img_file}")

    print("\n🎉 Database populated successfully!")

if __name__ == "__main__":
    populate()
    