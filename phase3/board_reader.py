"""Phase 3: turn a flat 800x800 board image into an 8x8 grid of '.', 'w', 'b'.
Pure vision: no chess library is imported here."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase2"))
from board_warp import SIZE, SQ, square_slice

MARGIN = int(SQ * 0.2)      # skip 20% on every side -> analyze the center 60%

# Piece evidence, measured against the saved EMPTY board:
#   white piece pixel : brighter than the empty square (a shadow can never do this)
#   black piece pixel : nearly black (below DARK_ABS) AND well below the empty square
# Shadows are mid-dark, so they count as neither.
BRIGHT_THR = 22             # a pixel this much brighter than empty = white evidence
WHITE_FRAC = 0.05           # share of center pixels with white evidence -> white piece
DARK_ABS = 60               # black-piece pixels must be darker than this (0-255)...
DARK_RATIO = 0.6            # ...and below this share of the empty square's brightness
PIXEL_THR = 25              # ...and at least this much darker than the empty square
FRAC_THR = 0.15             # share of center pixels with black evidence -> black piece
WHITE_VS_DARK = 0.25        # white wins if its pixels are >= 25% of the dark ones
                            # (a white piece with a big shadow beside it)
# COLOR evidence (needs the colour reference, see load_reference): the white pieces are warm
# cream, the board squares are neutral or green. A shadow darkens a square but barely changes
# its colour, so a colour change means a piece, even a white piece on a white square.
CHROMA_THR = 6.5            # LAB a/b distance from the empty square that counts as 'colour changed'
CHROMA_MIN_GRAY = 85        # colour evidence ignores pixels darker than this
CHROMA_FRAC = 0.10          # share of center pixels with a colour change -> white piece
ILLUM_LOW, ILLUM_HIGH = 0.5, 1.5   # pixels outside this ratio range are pieces, not lighting
ILLUM_DEADBAND = 0.85       # lighting dips milder than this are left alone
ILLUM_SIGMA = 5             # smoothing of the lighting map (map pixel = 8 px; 5 = about half a square)


def prep(warped):
    """Flat BGR board -> blurred gray (blur removes camera noise)."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


class RefImage(np.ndarray):
    """The empty-board reference as a gray image that also carries its colour (.lab).
    It behaves exactly like the old gray array everywhere else."""


def make_reference(bgr):
    """Flat BGR image of the EMPTY board -> reference (gray + colour)."""
    ref = prep(bgr).view(RefImage)
    ref.lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    return ref


def load_reference(path="reference.png"):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return make_reference(img)


def match_brightness(cur, ref):
    """Cancel ONE global lighting change (kept for experiments; read_grid now uses
    normalize_lighting, which also copes with shadows that cover only part of the board)."""
    gain = np.median(cur.astype(np.float32) / (ref.astype(np.float32) + 1.0))
    gain = float(np.clip(gain, 0.5, 2.0))
    return np.clip(cur.astype(np.float32) / gain, 0, 255).astype(np.uint8)


def illumination_map(cur, ref):
    """How much darker or brighter each area is than the empty board, as a smooth map.
    Only pixels that look like a plain lighting change (a ratio near the overall gain,
    within ILLUM_LOW..ILLUM_HIGH) vote. Pieces and their sharp cast shadows are far
    outside that range, so they cannot drag the estimate. What stays is the broad
    lighting: room brightness, an arm's shadow, the edge of a lamp's glow."""
    ratio = cur.astype(np.float32) / (ref.astype(np.float32) + 1.0)
    gain = float(np.clip(np.median(ratio), 0.4, 2.5))          # whole-board change first
    ratio = ratio / gain
    small = cv2.resize(ratio, (SIZE // 8, SIZE // 8), interpolation=cv2.INTER_AREA)
    vote = ((small >= ILLUM_LOW) & (small <= ILLUM_HIGH)).astype(np.float32)
    num = cv2.GaussianBlur(small * vote, (0, 0), ILLUM_SIGMA)
    den = cv2.GaussianBlur(vote, (0, 0), ILLUM_SIGMA)
    local = np.where(den > 0.02, num / np.maximum(den, 1e-6), 1.0).astype(np.float32)
    # Dead band: ignore small dips (shadow edges around pieces); only a clear, broad
    # shadow (local lighting below ILLUM_DEADBAND) is corrected.
    local = np.minimum(local / ILLUM_DEADBAND, 1.0)
    illum = cv2.resize(local, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR) * gain
    return np.clip(illum, 0.3, 2.5)


def normalize_lighting(cur, ref):
    """Divide out the broad lighting so only pieces (and their small cast shadows) differ."""
    return np.clip(cur.astype(np.float32) / illumination_map(cur, ref), 0, 255).astype(np.uint8)


def center(r, c):
    rs, cs = square_slice(r, c)
    return (slice(rs.start + MARGIN, rs.stop - MARGIN),
            slice(cs.start + MARGIN, cs.stop - MARGIN))


def read_grid(warped, ref_gray):
    """Compare the current flat board with the saved EMPTY board.
    `ref_gray` is a reference from load_reference() / make_reference() (gray + colour);
    a plain gray array also works but then white pieces on light squares are hard to see.
    Returns (grid, evidence). grid[r][c] is '.', 'w' or 'b'.
    evidence[r][c] says how strongly the square looks occupied: 1.0 is the
    threshold, above 1 means a piece (use it to tune the constants above)."""
    lab_ref = getattr(ref_gray, "lab", None)
    ref_gray = np.asarray(ref_gray)
    cur = normalize_lighting(prep(warped), ref_gray).astype(np.float32)
    ref = ref_gray.astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    white = cv2.morphologyEx(((cur - ref) > BRIGHT_THR).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    dark = ((cur < DARK_ABS) & (cur < DARK_RATIO * ref) & ((ref - cur) > PIXEL_THR))
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    chroma = None
    if lab_ref is not None and warped.ndim == 3:
        lab = cv2.cvtColor(cv2.GaussianBlur(warped, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        d = (lab - lab_ref)[..., 1:3]
        d = d - np.median(d.reshape(-1, 2), axis=0)              # cancel a white-balance drift
        # only a WARMER (cream) and not-dark pixel counts: a black piece on a green square
        # also changes colour, but it gets darker and more neutral, never warmer
        warm = (d[..., 1] > CHROMA_THR * 0.7) & (np.hypot(d[..., 0], d[..., 1]) > CHROMA_THR)
        warm &= cur > CHROMA_MIN_GRAY
        chroma = cv2.morphologyEx(warm.astype(np.uint8), cv2.MORPH_OPEN, kernel)

    grid = [["."] * 8 for _ in range(8)]
    evidence = np.zeros((8, 8))
    for r in range(8):
        for c in range(8):
            ctr = center(r, c)
            bf, df = white[ctr].mean(), dark[ctr].mean()
            if chroma is not None:                       # colour evidence counts as white evidence
                bf = max(bf, chroma[ctr].mean() * WHITE_FRAC / CHROMA_FRAC)
            evidence[r, c] = max(bf / WHITE_FRAC, df / FRAC_THR)
            if bf >= WHITE_FRAC and bf >= WHITE_VS_DARK * df:
                grid[r][c] = "w"
            elif df >= FRAC_THR:
                grid[r][c] = "b"
    return grid, evidence


def grid_to_text(grid):
    """Print rank 8 at the top (assumes White at the bottom)."""
    lines = []
    for r in range(8):
        lines.append(f"{8 - r}  " + " ".join(grid[r]))
    lines.append("   a b c d e f g h")
    return "\n".join(lines)


def starting_grid():
    """What the start position should look like (White at the bottom)."""
    g = [["."] * 8 for _ in range(8)]
    for c in range(8):
        g[0][c], g[1][c] = "b", "b"
        g[6][c], g[7][c] = "w", "w"
    return g
