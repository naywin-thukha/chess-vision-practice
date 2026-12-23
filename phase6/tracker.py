"""Phase 6: scoring logic with NO camera code and no windows.
Follows the TRUE game (from moves.txt) and checks, every time the board is still,
whether the vision reading identifies the move that was really played.
The tracker's board always follows the truth, so one mistake never spoils the
measurements of the moves after it. (Live, a mistake does carry on: that is
what the recovery keys and the fuzzy match are for.)"""
import os
import re
import sys

import chess

HERE = os.path.dirname(__file__)
for p in ("phase2", "phase4"):
    sys.path.insert(0, os.path.join(HERE, "..", p))
from motion import changed_squares
from move_matcher import board_to_grid, match_moves, match_moves_fuzzy, resolve


def parse_moves(text):
    """moves.txt -> list of chess.Move. Both sides, in order. UCI (e2e4) or SAN (Nf3, O-O).
    '#' starts a comment; move numbers like '1.' or '12...' and results are ignored."""
    board = chess.Board()
    moves = []
    for line in text.splitlines():
        line = line.split("#")[0]
        for token in line.split():
            token = re.sub(r"^\d+\.+", "", token)            # '1.e4' -> 'e4', '12...' -> ''
            if not token or token in ("1-0", "0-1", "1/2-1/2", "*"):
                continue
            try:
                move = board.parse_san(token)
            except ValueError:
                try:
                    move = board.parse_uci(token)
                except ValueError:
                    raise ValueError(f"moves.txt: '{token}' is not a legal move after "
                                     f"{len(moves)} moves ({' '.join(m.uci() for m in moves[-3:])})")
                if move not in board.legal_moves:
                    raise ValueError(f"moves.txt: '{token}' is not legal after {len(moves)} moves")
            board.push(move)
            moves.append(move)
    return moves


class Tracker:
    def __init__(self, truth_moves, tolerance=1):
        self.truth = truth_moves
        self.tolerance = tolerance
        self.board = chess.Board()
        self.k = 0                                  # truth moves confirmed so far

    def feed(self, grid):
        """One stable board reading -> an event dict with a 'kind':
        noop | gated | correct | wrong | unmatched | ambiguous | after_end"""
        changes = changed_squares(board_to_grid(self.board), grid)
        if not changes:
            return {"kind": "noop"}
        if len(changes) == 1 or len(changes) > 5:
            return {"kind": "gated", "changes": changes}
        if self.k >= len(self.truth):
            return {"kind": "after_end", "changes": changes}
        move, kind = resolve(match_moves(self.board, grid))
        fuzzy = False
        if kind == "none":
            move, kind = resolve(match_moves_fuzzy(self.board, grid, self.tolerance)[0])
            fuzzy = True
        if kind == "none":
            return {"kind": "unmatched", "changes": changes}
        if kind == "many":
            return {"kind": "ambiguous", "changes": changes}
        want = self.truth[self.k]
        if (move.from_square, move.to_square) == (want.from_square, want.to_square):
            self.board.push(want)
            self.k += 1
            return {"kind": "correct", "move": want, "fuzzy": fuzzy, "changes": changes}
        return {"kind": "wrong", "move": move, "expected": want, "changes": changes}
