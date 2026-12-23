"""Phase 6: camera bump detection.
If the tripod is knocked, the saved calibration is wrong and every reading is suspect.
We compare the current flat board with the saved empty-board reference using phase
correlation (it measures how far one picture is shifted from the other). The checkerboard
dominates the picture, so pieces on the squares barely matter."""
import cv2
import numpy as np

BUMP_PIXELS = 3.0     # a shift bigger than this (flat-board pixels; 100 px = 1 square) = bumped


def board_shift(flat_gray, ref_gray):
    """Returns (dx, dy, response). response near 1 = trustworthy, near 0 = no match."""
    a = ref_gray.astype(np.float32)
    b = flat_gray.astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    return float(dx), float(dy), float(response)


def camera_moved(dx, dy, threshold=BUMP_PIXELS):
    return max(abs(dx), abs(dy)) > threshold
