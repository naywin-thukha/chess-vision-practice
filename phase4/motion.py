"""Phase 4 (part 1): know WHEN to read the board, and WHAT changed.
Pure vision/grid logic: no chess library imported."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase2"))
from board_warp import square_name

STILL_FRAMES = 30        # ~1 second at 30 fps without motion -> board is "still"
MOTION_PIXEL_THR = 25    # a pixel counts as moving if it changed by more than this
MOTION_FRAC = 0.002      # ...and motion means this share of all pixels is moving


class StabilityDetector:
    """Feed it one blurred gray flat-board image per frame (phase3 prep()).
    update() returns True exactly ONCE each time the board settles after movement.
    The very first settle is reported too, so you get a starting snapshot."""

    def __init__(self, still_frames=STILL_FRAMES):
        self.still_frames = still_frames
        self.prev = None
        self.still = 0
        self.moved = True            # True so the first calm period reports

    def update(self, gray):
        if self.prev is None:
            self.prev = gray
            return False
        moving = (cv2.absdiff(gray, self.prev) > MOTION_PIXEL_THR).mean() > MOTION_FRAC
        self.prev = gray
        if moving:
            self.still = 0
            self.moved = True
            return False
        self.still += 1
        if self.moved and self.still >= self.still_frames:
            self.moved = False       # report once, then wait for new movement
            return True
        return False


def changed_squares(old_grid, new_grid):
    """List of (square, old, new), e.g. [('e2','w','.'), ('e4','.','w')]."""
    out = []
    for r in range(8):
        for c in range(8):
            if old_grid[r][c] != new_grid[r][c]:
                out.append((square_name(r, c), old_grid[r][c], new_grid[r][c]))
    return out


def describe_change(changes):
    """Name the pattern from the number of changed squares (a hint, not the answer)."""
    n = len(changes)
    if n == 0:
        return "no change"
    if n == 2:
        return "normal move or capture"
    if n == 3:
        return "en passant?"
    if n == 4:
        return "castling?"
    return "too many squares (hand in the way?)"


def plausible(changes):
    """A real chess move changes 2, 3 (en passant) or 4 (castling) squares.
    Anything else is a hand, a shadow or a bump: ignore it."""
    return 2 <= len(changes) <= 4
