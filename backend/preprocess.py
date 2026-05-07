import cv2
import numpy as np


def preprocess_face(frame, face):
    x, y, w, h = face

    x, y = max(0, x), max(0, y)

    face_img = frame[y : y + h, x : x + w]

    face_img = cv2.resize(face_img, (160, 160))
    
    # Enhanced lighting normalization for better embedding accuracy
    if face_img is not None and face_img.size > 0:
        # Convert to LAB for brightness-independent processing
        lab = cv2.cvtColor(face_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Use CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # Much better than simple histogram equalization for varying lighting
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Normalize L channel to 0-255 range for consistency
        l = cv2.normalize(l, None, 0, 255, cv2.NORM_MINMAX)
        
        lab = cv2.merge([l, a, b])
        face_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Additional: normalize intensity across channels
        # Reduces sensitivity to overall brightness changes
        face_img = face_img.astype(np.float32)
        face_img = cv2.normalize(face_img, None, 0, 255, cv2.NORM_MINMAX)
        face_img = face_img.astype(np.uint8)

    return face_img
