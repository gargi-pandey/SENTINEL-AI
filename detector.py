import cv2
import face_recognition
import numpy as np
from DATABASE.operations import find_match


def process_frame(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame, model="hog")

    if not face_locations:
        return []

    face_embeddings = face_recognition.face_encodings(rgb_frame, face_locations)
    results = []

    for embedding, location in zip(face_embeddings, face_locations):
        top, right, bottom, left = location

        match = find_match(embedding, person_type="criminal")
        if match:
            label = match["name"]
            person_type = "criminal"
            similarity = match["similarity"]
        else:
            match = find_match(embedding, person_type="normal")
            if match:
                label = match["name"]
                person_type = "normal"
                similarity = match["similarity"]
            else:
                label = "Unknown"
                person_type = "unknown"
                similarity = 0.0

        results.append({
            "name": label,
            "type": person_type,
            "similarity": round(similarity, 4),
            "location": {
                "top": top,
                "right": right,
                "bottom": bottom,
                "left": left
            }
        })

    return results


def draw_results(frame, results):
    for r in results:
        loc = r["location"]
        top, right, bottom, left = (
            loc["top"], loc["right"], loc["bottom"], loc["left"]
        )

        if r["type"] == "criminal":
            color = (0, 0, 255)
        elif r["type"] == "normal":
            color = (0, 255, 0)
        else:
            color = (0, 255, 255)

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        label_text = f"{r['name']} ({r['similarity']:.2f})"
        cv2.rectangle(frame, (left, bottom - 25), (right, bottom), color, cv2.FILLED)
        cv2.putText(frame, label_text, (left + 4, bottom - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return frame


def process_image(image_path):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"❌ Image nahi mili: {image_path}")
        return None, []
    results = process_frame(frame)
    annotated = draw_results(frame, results)
    return annotated, results


def process_video(video_path, skip_frames=2):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Video nahi khuli: {video_path}")
        return

    frame_count = 0
    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1
        if frame_count % skip_frames != 0:
            continue

        results = process_frame(frame)
        annotated = draw_results(frame, results)
        cv2.imshow("Video Detection", annotated)

        for r in results:
            if r["type"] == "criminal":
                print(f"🚨 CRIMINAL DETECTED: {r['name']} | Similarity: {r['similarity']}")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def process_cctv(source=0, skip_frames=3):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ CCTV connect nahi hua: {source}")
        return

    frame_count = 0
    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1
        if frame_count % skip_frames != 0:
            continue

        results = process_frame(frame)
        annotated = draw_results(frame, results)
        cv2.imshow("CCTV Live Feed", annotated)

        for r in results:
            if r["type"] == "criminal":
                print(f"🚨 ALERT! CRIMINAL: {r['name']} | Similarity: {r['similarity']}")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()