"""Phase 6: make a FAKE recorded game (no camera needed) to test the replay tools.
A simulated tilted camera films a random game: a hand sweeps over the board for every
move, sometimes rests on it, and pieces cast shadows. Optional lighting changes and a
deliberate mistake, so you can see what the failure logging produces.

    python3 phase6/make_demo_recording.py recordings/demo --plies 14
    python3 phase6/make_demo_recording.py recordings/dim --plies 10 --gain 0.7 --shadows
    python3 phase6/make_demo_recording.py recordings/bad --plies 10 --glitch
"""
import argparse
import os
import random
import sys

import chess
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("phase2", "phase3", "phase4"):
    sys.path.insert(0, os.path.join(HERE, "..", p))
from board_warp import SIZE, SQ, save_calibration, warp, get_matrix
from board_reader import prep
from move_matcher import board_to_grid

LIGHT, DARK, WHITE_P, BLACK_P = 190, 100, 245, 30
CORNERS = [(300, 120), (900, 160), (1000, 640), (200, 600)]          # TL TR BR BL in the camera
TO_CAMERA = cv2.getPerspectiveTransform(
    np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]]), np.float32(CORNERS))
FPS = 30


def camera_image(grid, gain=1.0, shadows=False, radius=18):
    """Clean (noise-free) camera picture of a board position."""
    flat = np.zeros((SIZE, SIZE, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            flat[r*SQ:(r+1)*SQ, c*SQ:(c+1)*SQ] = LIGHT if (r + c) % 2 == 0 else DARK
    if shadows:
        shade = np.ones((SIZE, SIZE), np.float32)
        for r in range(8):
            for c in range(8):
                if grid[r][c] != ".":
                    cv2.ellipse(shade, (c*SQ + 76, r*SQ + 70), (34, 26), 0, 0, 360, 0.5, -1)
        shade = cv2.GaussianBlur(shade, (0, 0), 6)
        flat = (flat.astype(np.float32) * shade[..., None]).astype(np.uint8)
    for r in range(8):
        for c in range(8):
            if grid[r][c] != ".":
                v = WHITE_P if grid[r][c] == "w" else BLACK_P
                cv2.circle(flat, (c*SQ + 50, r*SQ + 50), radius, (v, v, v), -1)
    cam = cv2.warpPerspective(flat, TO_CAMERA, (1280, 720), borderValue=(50, 50, 50))
    return (cam.astype(np.float32) * gain)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--plies", type=int, default=14)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gain", type=float, default=1.0, help="room brightness, e.g. 0.7 = dim")
    ap.add_argument("--shadows", action="store_true")
    ap.add_argument("--glitch", action="store_true", help="put an impossible position on the board once")
    args = ap.parse_args()

    os.makedirs(args.folder, exist_ok=True)
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    noise_pool = [nrng.normal(0, 3, (720, 1280, 3)).astype(np.float32) for _ in range(12)]
    writer = cv2.VideoWriter(os.path.join(args.folder, "video.avi"),
                             cv2.VideoWriter_fourcc(*"MJPG"), FPS, (1280, 720))
    counter = [0]

    def emit(img, hand=None, n=1):
        for _ in range(n):
            frame = img.copy()
            if hand:
                x, y, w, h = hand(_) if callable(hand) else hand
                cv2.rectangle(frame, (x, y), (x + w, y + h), (150, 150, 150), -1)
            frame += noise_pool[counter[0] % len(noise_pool)]
            counter[0] += 1
            writer.write(np.clip(frame, 0, 255).astype(np.uint8))

    def settle(grid, seconds=1.6):
        emit(camera_image(grid, args.gain, args.shadows), n=int(seconds * FPS))

    def hand_move(grid_after, frames=20):
        sweep = lambda i: (300 + i * 20, 250, 120, 80)
        emit(camera_image(grid_after, args.gain, args.shadows), hand=sweep, n=frames)

    board = chess.Board()
    empty = [["."] * 8 for _ in range(8)]
    # calibration + empty-board reference, as the real scripts would save them
    save_calibration(CORNERS, os.path.join(args.folder, "calibration.json"))
    ref_cam = np.clip(camera_image(empty, args.gain, False) + noise_pool[0], 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(args.folder, "reference.png"), warp(ref_cam, get_matrix(CORNERS)))

    settle(board_to_grid(board), 2.5)                          # calm start
    ucis, glitch_at = [], args.plies // 2
    for ply in range(args.plies):
        if board.is_game_over():
            break
        move = rng.choice(list(board.legal_moves))
        ucis.append(move.uci())
        board.push(move)
        grid = board_to_grid(board)
        hand_move(grid)                                        # a hand moves the piece
        if ply % 5 == 3:                                       # a hand RESTING on the board
            emit(camera_image(grid, args.gain, args.shadows), hand=(350, 250, 380, 240), n=60)
        settle(grid)
        if args.glitch and ply == glitch_at:                   # an impossible position, after a good move
            bad = [row[:] for row in grid]
            bad[6][0], bad[6][7] = ".", "."
            bad[3][0], bad[3][7] = "w", "w"
            hand_move(bad)
            settle(bad, 1.6)
            hand_move(grid)
            settle(grid)
    settle(board_to_grid(board), 1.0)
    writer.release()
    with open(os.path.join(args.folder, "moves.txt"), "w") as f:
        f.write("# the moves that were really played, both sides, in order\n" + " ".join(ucis) + "\n")
    print(f"wrote {args.folder}: {len(ucis)} plies, {counter[0]} frames ({counter[0] / FPS:.0f}s)")


if __name__ == "__main__":
    main()
