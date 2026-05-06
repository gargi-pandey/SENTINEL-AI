from mtcnn import MTCNN
import cv2
import numpy as np

detector = MTCNN()


def enhance_frame_for_detection(frame):
    """
    Enhance frame for better face detection:
    - Apply unsharp mask to sharpen
    - Use CLAHE for contrast enhancement
    - Reduce blur effects
    """
    # Convert to LAB for better contrast control
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    
    lab = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    # Apply unsharp mask to sharpen (reduces blur)
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    sharpened = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
    
    return sharpened


def detect_faces(frame):
    # Enhance frame for better detection
    enhanced = enhance_frame_for_detection(frame)
    
    # MTCNN expects RGB input
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    results = detector.detect_faces(rgb)

    faces = []
    h, w = frame.shape[:2]

    for result in results:
        x, y, width, height = result["box"]

        # Clamp invalid boxes to frame boundaries
        x = max(0, x)
        y = max(0, y)
        width = min(width, w - x)
        height = min(height, h - y)

        if width > 0 and height > 0:
            faces.append((x, y, width, height))

    return faces
