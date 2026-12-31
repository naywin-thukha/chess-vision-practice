"""Phase 4 (evening): camera + python-chess. Play moves by hand; the program names them.

Needs calibration.json (Phase 2) and reference.png (Phase 3).
Set up the starting position, White at the bottom of the picture, then run this.
Keys:  u = undo the last move (if the program got one wrong)
       n = new game (board back to the start position)
       q = quit
Run from the repo root:  python3 phase4/phase4_game_live.py [camera index or URL]
"""
import os
import sys

import chess
import cv2

HERE = os.path.dirname(__file__)
for p in ("phase1", "phase2", "phase3"):
    sys.path.insert(0, os.path.join(HERE, "..", p))
sys.path.insert(0, HERE)
from board_reader import make_reference, prep, read_grid
from board_warp import draw_grid, load_calibration, warp
from move_matcher import (board_to_grid, grid_distance, match_moves,
                          match_moves_fuzzy, resolve, with_promotion)
from motion import StabilityDetector, changed_squares, describe_change, plausible
from phase1_capture import LatestFrame


def ask_promotion(move):
    text = input("Promotion! Piece? q/r/b/n (Enter = queen): ").strip().lower()
    return with_promotion(move, text) if text in ("r", "b", "n") else move


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "0"
    loaded = load_calibration()
    if not loaded or not os.path.exists("reference.png"):
        sys.exit("Need calibration.json (phase 2) and reference.png (phase 3) in this folder.")
    matrix = loaded[1]
    ref = make_reference(cv2.imread("reference.png"))

    stream = LatestFrame(int(arg) if arg.isdigit() else arg)
    if not stream.running:
        sys.exit("Could not open the video source")

    board = chess.Board()
    detector = StabilityDetector()
    status = "set up the start position"
    last_san = ""

    while True:
        frame = stream.read()
        if frame is None:
            cv2.waitKey(10)
            continue
        flat = warp(frame, matrix)

        if detector.update(prep(flat)):
            grid, _ = read_grid(flat, ref)
            changes = changed_squares(board_to_grid(board), grid)
            if not changes:
                status = "in sync"
            elif len(changes) == 1 or len(changes) > 5:
                status = "waiting: " + describe_change(changes)
                print(status)
            else:
                move, kind = resolve(match_moves(board, grid))
                doubtful = ""
                if kind == "none":
                    # No exact match: maybe ONE square was misread (shadow, glare).
                    # Accept the closest legal move only if it is the single best one.
                    hits, _ = match_moves_fuzzy(board, grid, tolerance=1)
                    move, kind = resolve(hits)
                    if kind in ("one", "promotion"):
                        board.push(move)
                        wrong_sq = [s for s, _, _ in changed_squares(board_to_grid(board), grid)]
                        board.pop()
                        doubtful = " (1 square looked odd: " + ", ".join(wrong_sq) + ")"
                if kind in ("one", "promotion"):
                    if kind == "promotion":
                        move = ask_promotion(move)
                    san = board.san(move)
                    number = board.fullmove_number
                    mover = "White" if board.turn == chess.WHITE else "Black"
                    board.push(move)
                    status = f"{mover}: {san}"
                    print(f"{number}. {mover} {san}   ({move.uci()}){doubtful}")
                    if board.is_game_over():
                        print("Game over:", board.result())
                elif kind == "none":
                    status = "NO legal move matches"
                    print(status, [s for s, _, _ in changes], "- fix the board")
                else:
                    status = "several moves match"
                    print(status)
        elif detector.still == 0:
            status = "MOVING"

        view = flat.copy()
        draw_grid(view, labels=False)
        cv2.putText(view, status, (10, 785), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imshow("flat board", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("u") and board.move_stack:
            print("undo:", board.pop().uci())
        elif key == ord("n"):
            board = chess.Board()
            print("new game")

    stream.release()
    cv2.destroyAllWindows()
    for _ in range(4):
        cv2.waitKey(1)


if __name__ == "__main__":
    main()
