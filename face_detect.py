from mtcnn import MTCNN
import cv2

detector = MTCNN()

def detect_faces(frame):
    # MTCNN expects RGB input
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.detect_faces(rgb)

    faces = []
    h, w = frame.shape[:2]

    for result in results:
        x, y, width, height = result['box']

        # Clamp invalid boxes to frame boundaries
        x = max(0, x)
        y = max(0, y)
        width = min(width, w - x)
        height = min(height, h - y)

        if width > 0 and height > 0:
            faces.append((x, y, width, height))

    return faces