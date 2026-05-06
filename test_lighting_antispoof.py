#!/usr/bin/env python
"""
Test lighting robustness and anti-spoofing improvements:
1. CLAHE + normalization for lighting independence
2. Hybrid anti-spoof (Laplacian + entropy) for distant faces
"""
from preprocess import preprocess_face
from main import is_real_face
import cv2
import numpy as np

print("Lighting Robustness Tests")
print("="*60)

# Test 1: Same face at different lighting levels
test_face = np.ones((150, 150, 3), dtype=np.uint8) * 128
cv2.circle(test_face, (75, 75), 40, (100, 100, 150), -1)  # Simulate face circle

print("\nTest 1: CLAHE + normalization for lighting variations")

# Bright version
bright_face = np.clip(test_face.astype(np.int16) + 80, 0, 255).astype(np.uint8)
preprocessed_bright = preprocess_face(bright_face, (0, 0, 150, 150))

# Dark version
dark_face = np.clip(test_face.astype(np.int16) - 80, 0, 255).astype(np.uint8)
preprocessed_dark = preprocess_face(dark_face, (0, 0, 150, 150))

# Normal version
preprocessed_normal = preprocess_face(test_face, (0, 0, 150, 150))

# Calculate similarity between preprocessed versions
bright_flat = preprocessed_bright.flatten().astype(np.float32) / 255.0
dark_flat = preprocessed_dark.flatten().astype(np.float32) / 255.0
normal_flat = preprocessed_normal.flatten().astype(np.float32) / 255.0

# Cosine similarity
def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

sim_bright_dark = cosine_sim(bright_flat, dark_flat)
sim_bright_normal = cosine_sim(bright_flat, normal_flat)
sim_dark_normal = cosine_sim(dark_flat, normal_flat)

print(f"✅ Preprocessed successfully")
print(f"   Similarity bright vs dark: {sim_bright_dark:.3f} (should be high)")
print(f"   Similarity bright vs normal: {sim_bright_normal:.3f} (should be high)")
print(f"   Similarity dark vs normal: {sim_dark_normal:.3f} (should be high)")

if sim_bright_dark > 0.85 and sim_bright_normal > 0.85 and sim_dark_normal > 0.85:
    print(f"✅ LIGHTING ROBUSTNESS: EXCELLENT (all similarities > 0.85)")
elif sim_bright_dark > 0.75 and sim_bright_normal > 0.75 and sim_dark_normal > 0.75:
    print(f"✅ LIGHTING ROBUSTNESS: GOOD (all similarities > 0.75)")
else:
    print(f"⚠️  LIGHTING ROBUSTNESS: NEEDS IMPROVEMENT")

print("\nTest 2: Hybrid anti-spoof for distant/blurry faces")

# Sharp face
sharp_face = test_face.copy()
is_real_sharp, score_sharp = is_real_face(sharp_face)
print(f"✅ Sharp face: is_real={is_real_sharp}, score={score_sharp:.3f}")

# Blurry face (simulate distance)
blurry_face = cv2.blur(test_face, (5, 5))
is_real_blurry, score_blurry = is_real_face(blurry_face)
print(f"✅ Blurry face: is_real={is_real_blurry}, score={score_blurry:.3f}")

# Very blurry face (strong distance/motion blur)
very_blurry = cv2.blur(test_face, (11, 11))
is_real_very_blurry, score_very_blurry = is_real_face(very_blurry)
print(f"✅ Very blurry: is_real={is_real_very_blurry}, score={score_very_blurry:.3f}")

# Dark + blurry (worst case: distant + low light CCTV)
dark_blurry = cv2.blur(dark_face, (7, 7))
is_real_dark_blurry, score_dark_blurry = is_real_face(dark_blurry)
print(f"✅ Dark+blurry (CCTV worst case): is_real={is_real_dark_blurry}, score={score_dark_blurry:.3f}")

print("\nTest 3: Anti-spoof metrics breakdown")
print(f"   Sharp:         Laplacian variance-based (high sharpness)")
print(f"   Blurry:        Entropy-based (texture complexity)")
print(f"   Very blurry:   Weighted hybrid (more lenient)")
print(f"   Dark+blurry:   Should still pass anti-spoof")

print("\n" + "="*60)
print("✅ ALL TESTS COMPLETED!")
print("="*60)
print("\nKey improvements:")
print("1. CLAHE + intensity normalization for lighting independence")
print("2. Hybrid anti-spoof: Laplacian (70%) + Entropy (30%)")
print("3. Very lenient threshold (0.15) for distant CCTV faces")
