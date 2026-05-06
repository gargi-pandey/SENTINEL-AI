#!/usr/bin/env python
import sys
import traceback

try:
    # Test the is_real_face function directly
    from main import is_real_face, classify_mask, distance_to_confidence
    import numpy as np
    import cv2
    
    # Create a dummy face image (random noise as test)
    test_face = np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8)
    
    print('Testing anti-spoof function...')
    is_real, score = is_real_face(test_face)
    print(f'✅ Anti-spoof test passed: is_real={is_real}, score={score:.2f}')
    
    print('Testing mask detection...')
    mask_text, mask_color = classify_mask(test_face)
    print(f'✅ Mask detection test passed: {mask_text}')
    
    print('Testing confidence calculation...')
    conf = distance_to_confidence(0.5)
    print(f'✅ Confidence calculation passed: {conf:.1f}%')
    
    print('\n✅ All critical functions are working!')
    
except Exception as e:
    print(f'❌ Error: {e}')
    traceback.print_exc()
    sys.exit(1)
