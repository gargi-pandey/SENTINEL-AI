import cv2

def preprocess_face(frame, face):
    x, y, w, h = face

    x, y = max(0, x), max(0, y)

    face_img = frame[y:y+h, x:x+w]

    face_img = cv2.resize(face_img, (160, 160))

    return face_img