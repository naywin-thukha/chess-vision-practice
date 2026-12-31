"""Phase 5: camera + python-chess + Stockfish. The opponent plays by hand; the program
reads the move, Stockfish answers, the command appears on screen as text and an arrow,
you play it by hand, and the program checks the board before the game goes on.

Needs calibration.json (phase 2) and reference.png (phase 3) in the folder you run from.
Keys:  u = undo the last accepted move       n = new game (set up the start position first)
       d = print how the camera board differs from what is expected      q = quit
Run from the repo root:
    python3 phase5/phase5_live.py [camera index or URL] [--color black|white] [--time 0.5] [--level 0-20]
--color is the ENGINE's colour (default black: you and a friend play White, Stockfish plays Black).
White must be at the bottom of the camera picture.
"""
import argparse
import os
import sys

import chess
import cv2
import numpy as np

HERE = os.path.dirname(__file__)
for p in ("phase1", "phase2", "phase3", "phase4"):
    sys.path.insert(0, os.path.join(HERE, "..", p))
sys.path.insert(0, HERE)
import board_warp
from board_reader import make_reference, prep, read_grid
from board_warp import SQ, draw_grid, load_calibration, warp
from chess_system import (GAME_OVER, WAIT_EXECUTION, ChessSystem, HumanExecutor,
                          StockfishPlayer)
from motion import StabilityDetector, changed_squares
from move_matcher import board_to_grid, with_promotion
from phase1_capture import LatestFrame


def square_center(name):
    """'e4' -> pixel centre of that square on the flat board image."""
    file_, rank = "abcdefgh".index(name[0]), int(name[1]) - 1
    if board_warp.WHITE_AT_BOTTOM:
        col, row = file_, 7 - rank
    else:
        col, row = 7 - file_, rank
    return col * SQ + SQ // 2, row * SQ + SQ // 2


def draw_command(img, board, move):
    """Arrow for the engine's move (and for the rook when castling)."""
    def arrow(a, b, color):
        cv2.arrowedLine(img, square_center(a), square_center(b), color, 8, tipLength=0.25)
    f, t = chess.square_name(move.from_square), chess.square_name(move.to_square)
    arrow(f, t, (0, 200, 0))
    if board.is_castling(move):
        rank = t[1]
        rook = ("h" + rank, "f" + rank) if t[0] == "g" else ("a" + rank, "d" + rank)
        arrow(rook[0], rook[1], (200, 120, 0))
    if board.is_en_passant(move):                       # mark the pawn to remove
        cv2.drawMarker(img, square_center(t[0] + f[1]), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 60, 6)
    elif board.is_capture(move):
        cv2.drawMarker(img, square_center(t), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 60, 6)


def ask_promotion(move):
    text = input("Opponent promoted! Piece? q/r/b/n (Enter = queen): ").strip().lower()
    return with_promotion(move, text) if text in ("r", "b", "n") else move


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", default="0")
    ap.add_argument("--color", choices=["black", "white"], default="black")
    ap.add_argument("--time", type=float, default=0.5, help="engine thinking time in seconds")
    ap.add_argument("--level", type=int, default=None, help="Stockfish skill 0-20")
    ap.add_argument("--engine", default=None, help="path to the stockfish program")
    args = ap.parse_args()

    loaded = load_calibration()
    if not loaded or not os.path.exists("reference.png"):
        sys.exit("Need calibration.json (phase 2) and reference.png (phase 3) in this folder.")
    matrix = loaded[1]
    ref = make_reference(cv2.imread("reference.png"))

    engine = StockfishPlayer(args.engine, seconds=args.time, level=args.level)
    system = ChessSystem(engine, HumanExecutor(),
                         chess.BLACK if args.color == "black" else chess.WHITE,
                         ask_promotion=ask_promotion)

    stream = LatestFrame(int(args.source) if args.source.isdigit() else args.source)
    if not stream.running:
        engine.close()
        sys.exit("Could not open the video source")

    detector = StabilityDetector()
    lines = []                                           # messages shown on screen

    def show(messages):
        for m in messages:
            print(m)
            lines.append(m)
        del lines[:-4]

    print(f"Engine plays {args.color}. Set up the start position, hands off the board.")
    show(system.start())
    cv2.namedWindow("chess", cv2.WINDOW_NORMAL)

    last_grid = None
    while True:
        frame = stream.read()
        if frame is None:
            cv2.waitKey(10)
            continue
        flat = warp(frame, matrix)

        if detector.update(prep(flat)):
            last_grid, _ = read_grid(flat, ref)
            show(system.on_stable_grid(last_grid))
        moving = detector.still < 3

        view = flat.copy()
        draw_grid(view, labels=False)
        if system.state == WAIT_EXECUTION and system.pending:
            draw_command(view, system.board, system.pending)
        panel = np.full((170, 800, 3), 255, np.uint8)         # text panel UNDER the board
        cv2.putText(panel, "MOVING" if moving else system.status, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 200), 2)
        for i, text in enumerate(lines[-4:]):
            cv2.putText(panel, text[:62], (10, 80 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        view = np.vstack([view, panel])
        cv2.imshow("chess", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("u"):
            show(system.undo())
        elif key == ord("n"):
            show(system.new_game())
        elif key == ord("d") and last_grid:
            exp = board_to_grid(system.board)
            diffs = changed_squares(exp, last_grid)
            print("camera differs from the expected position on:", diffs or "nothing")

    stream.release()
    engine.close()
    cv2.destroyAllWindows()
    for _ in range(4):
        cv2.waitKey(1)


if __name__ == "__main__":
    main()
