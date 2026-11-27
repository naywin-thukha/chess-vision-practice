"""Phase 4 self-test (no camera): simulate frames of a game, with a hand moving
a piece and a hand resting on the board, and check what gets reported.
Run from the repo root:  python3 phase4/phase4_selftest.py
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(__file__)
for p in ("phase2", "phase3", "phase4"):
    sys.path.insert(0, os.path.join(HERE, "..", p))
from board_reader import prep, read_grid, starting_grid
from board_warp import SIZE, SQ, get_matrix, warp
from motion import StabilityDetector, changed_squares, plausible

LIGHT, DARK, WHITE_P, BLACK_P = 190, 100, 245, 30
CORNERS = [(300, 120), (900, 160), (1000, 640), (200, 600)]
TO_CAMERA = cv2.getPerspectiveTransform(
    np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]]), np.float32(CORNERS))
MATRIX = get_matrix(CORNERS)
RNG = np.random.default_rng(1)


def frame_of(grid, hand=None):
    flat = np.zeros((SIZE, SIZE, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            flat[r*SQ:(r+1)*SQ, c*SQ:(c+1)*SQ] = LIGHT if (r + c) % 2 == 0 else DARK
            if grid[r][c] != ".":
                v = WHITE_P if grid[r][c] == "w" else BLACK_P
                cv2.circle(flat, (c*SQ + 50, r*SQ + 50), 30, (v, v, v), -1)
    cam = cv2.warpPerspective(flat, TO_CAMERA, (1280, 720), borderValue=(50, 50, 50))
    if hand:                                     # (x, y, w, h) skin-colored box in the camera
        x, y, w, h = hand
        cv2.rectangle(cam, (x, y), (x + w, y + h), (150, 150, 150), -1)
    cam = cam.astype(np.float32) + RNG.normal(0, 3, cam.shape)
    return np.clip(cam, 0, 255).astype(np.uint8)


empty = [["."] * 8 for _ in range(8)]
ref = prep(warp(frame_of(empty), MATRIX))
det = StabilityDetector(still_frames=30)
baseline = None
reports = []


def feed(grid, n, hand_fn=None):
    """Feed n frames of the same board; hand_fn(i) gives a moving hand box."""
    global baseline
    for i in range(n):
        flat = warp(frame_of(grid, hand_fn(i) if hand_fn else None), MATRIX)
        if det.update(prep(flat)):
            g, _ = read_grid(flat, ref)
            if baseline is None:
                baseline = g
                reports.append("baseline")
                continue
            ch = changed_squares(baseline, g)
            if not ch:
                reports.append("nothing")
            elif plausible(ch):
                reports.append([s for s, _, _ in ch])
                baseline = g
            else:
                reports.append(f"ignored {len(ch)}")


board = starting_grid()
feed(board, 40)                                        # 1. calm start -> baseline
moving_hand = lambda i: (350 + i * 15, 300, 120, 80)   # 2. a hand sweeping across
feed(board, 12, moving_hand)                           #    (moving) ...
after_e4 = [row[:] for row in board]
after_e4[6][4], after_e4[4][4] = ".", "w"
feed(after_e4, 40)                                     # 3. e2-e4 played, hand gone
feed(after_e4, 40, lambda i: (350, 250, 400, 250))     # 4. hand RESTING over the board
feed(after_e4, 40)                                     # 5. hand leaves, same position
after_d5 = [row[:] for row in after_e4]
after_d5[1][3], after_d5[3][3] = ".", "b"
feed(after_d5, 40)                                     # 6. ...d7-d5
after_cap = [row[:] for row in after_d5]
after_cap[4][4], after_cap[3][3] = ".", "w"
feed(after_cap, 40)                                    # 7. exd5: a capture

for r in reports:
    print(r)
expect = ["baseline", ["e2", "e4"], "ignored", "nothing", ["d7", "d5"], ["d5", "e4"]]
got = [r if not (isinstance(r, str) and r.startswith("ignored")) else "ignored" for r in reports]
got = [sorted(r) if isinstance(r, list) else r for r in got]
exp = [sorted(r) if isinstance(r, list) else r for r in expect]
assert got == exp, f"\nexpected {exp}\n     got {got}"
print("OK: one report per move, hand motion and resting hand cause no false moves")
