"""Self-test (no camera) for the 9-point calibration.
Simulates an off-centre camera with a slightly bent lens and sloppy clicks, then
compares the old 4-corner fit with the new 9-point fit.
Run from the repo root:  python3 phase2/phase2_fit_selftest.py
"""
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from board_warp import (GRID_PTS, SIZE, fit_matrix, load_calibration,
                        project_back, save_calibration, save_fit)
from calib_state import CalibState

rng = np.random.default_rng(3)
W, H = 1280, 720
CX, CY = W / 2, H / 2

# Camera sits to the left and low: strong perspective, not centred on the board.
TRUE = cv2.getPerspectiveTransform(
    np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]]),
    np.float32([[420, 90], [1010, 140], [1120, 650], [330, 600]]))


def to_camera(flat_pts, k=-0.00000012):
    """flat board point -> camera pixel, with mild barrel distortion."""
    p = cv2.perspectiveTransform(np.float32(flat_pts).reshape(-1, 1, 2), TRUE).reshape(-1, 2)
    d = p - [CX, CY]
    r2 = (d ** 2).sum(axis=1, keepdims=True)
    return p + d * k * r2


# All 81 grid intersections (what we want to be accurate everywhere)
ticks = np.arange(9) * SIZE / 8
grid81 = np.float32([[x, y] for y in ticks for x in ticks])
cam81 = to_camera(grid81)


def error(matrix):
    """RMS distance (in flat-board pixels) between where the fit puts each intersection
    and where it should be. 100 px = one square."""
    got = cv2.perspectiveTransform(cam81.reshape(-1, 1, 2).astype(np.float32), matrix).reshape(-1, 2)
    return float(np.sqrt(((got - grid81) ** 2).sum(axis=1).mean()))


results4, results9 = [], []
for trial in range(30):
    clicks = to_camera(GRID_PTS) + rng.normal(0, 2.0, (9, 2))      # 2 px of click error
    four = [(s, *clicks[s]) for s in (0, 2, 4, 6)]
    nine = [(s, *clicks[s]) for s in range(9)]
    results4.append(error(fit_matrix(four)))
    results9.append(error(fit_matrix(nine)))

e4, e9 = np.mean(results4), np.mean(results9)
print(f"average grid error, 4 corners : {e4:5.1f} px  ({e4 / 100:.2f} of a square)")
print(f"average grid error, 9 points  : {e9:5.1f} px  ({e9 / 100:.2f} of a square)")
assert e9 < e4, "9 points should be more accurate than 4"

# CalibState: click corners, drag one middle point, check it is used
st = CalibState()
corners = to_camera(GRID_PTS)[[0, 2, 4, 6]]
for p in corners:
    assert st.add_corner(*p) is None
assert st.ready() and st.matrix is not None
before = error(st.matrix)
mid = to_camera(GRID_PTS)[8]
st.press(st.pos[8][0] + 3, st.pos[8][1] - 2)          # grab the predicted centre ring
assert st.dragging == 8
st.drag(*mid)
st.release()
assert st.user[8]
after = error(st.matrix)
print(f"CalibState: error {before:.1f} px -> {after:.1f} px after dragging the centre point")
assert after < before

# Wrong click order is rejected
bad = CalibState()
msgs = [bad.add_corner(*p) for p in corners[[1, 0, 2, 3]]]
assert msgs[-1] and not bad.ready()

# Save / load round trip, and the old 4-corner file format still loads
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "calibration.json")
    save_fit(st.fit(), path)
    from board_warp import load_calibration as lc
    c, m = lc(path)
    assert np.allclose(m / m[2, 2], st.matrix / st.matrix[2, 2], atol=1e-6)
    save_calibration([tuple(p) for p in corners], path)       # old format
    c2, m2 = lc(path)
    assert m2.shape == (3, 3)
print("save/load (new and old file formats) OK")
