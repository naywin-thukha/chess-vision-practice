"""Phase 4 part 2 self-test (no camera): the matcher must find the right move for
normal moves, captures, castling, en passant and promotion, and reject nonsense.
Run from the repo root:  python3 phase4/phase4_legal_selftest.py
"""
import copy
import os
import random
import sys

import chess

sys.path.insert(0, os.path.dirname(__file__))
from move_matcher import board_to_grid, match_moves, match_moves_fuzzy, resolve


def play_and_check(board, san_moves):
    for san in san_moves:
        move = board.parse_san(san)
        before = board.copy()
        board.push(move)
        observed = board_to_grid(board)            # what the camera would see
        got, kind = resolve(match_moves(before, observed))
        assert got == move, f"{san}: expected {move}, got {got} ({kind})"
        yield san, kind


# 1. Normal moves, captures and kingside castling (Ruy Lopez, Exchange variation)
b = chess.Board()
kinds = dict(play_and_check(b, ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", "O-O"]))
print("opening, capture and castling OK")

# 2. En passant: 3 squares change
b = chess.Board()
list(play_and_check(b, ["e4", "a6", "e5", "d5"]))
assert b.is_en_passant(b.parse_san("exd6"))
list(play_and_check(b, ["exd6"]))
print("en passant OK")

# 3. Queenside castling for Black
b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")
list(play_and_check(b, ["O-O-O"]))
print("black queenside castling OK")

# 4. Promotion: four moves look the same, so the matcher defaults to queen
b = chess.Board("8/P6k/8/8/8/8/8/K7 w - - 0 1")
move = b.parse_san("a8=Q")
before = b.copy()
b.push(move)
hits = match_moves(before, board_to_grid(b))
assert len(hits) == 4
got, kind = resolve(hits)
assert kind == "promotion" and got == move
print("promotion: 4 candidates -> default queen OK")

# 5. Nonsense must match nothing (zero matches = wait for the board to be fixed)
b = chess.Board()
bad = board_to_grid(b)
bad[6][4] = "."                                    # e2 vanished and nothing arrived
assert resolve(match_moves(b, bad)) == (None, "none")
bad = board_to_grid(b)
bad[4][4] = "w"                                    # a piece appeared with nothing leaving
assert resolve(match_moves(b, bad)) == (None, "none")
print("illegal / half-finished changes match nothing OK")

# 6. Stress test: 40 random games, every single move must be found uniquely
random.seed(5)
total = promos = 0
for _ in range(40):
    b = chess.Board()
    for _ in range(300):
        if b.is_game_over():
            break
        move = random.choice(list(b.legal_moves))
        before = b.copy()
        b.push(move)
        got, kind = resolve(match_moves(before, board_to_grid(b)))
        total += 1
        if move.promotion:
            promos += 1
            assert kind == "promotion" and (got.from_square, got.to_square) == (move.from_square, move.to_square)
        else:
            assert got == move and kind == "one", f"{move} -> {got} {kind}"
print(f"stress test OK: {total} random moves matched exactly ({promos} promotions)")

# 7. One misread square (a shadow flips a square): exact matching fails, the fuzzy
#    fallback must find the right move, and must NEVER return a wrong one.
random.seed(9)
right = ambiguous = wrong = 0
for _ in range(30):
    b = chess.Board()
    for _ in range(120):
        if b.is_game_over():
            break
        move = random.choice(list(b.legal_moves))
        before = b.copy()
        b.push(move)
        obs = board_to_grid(b)
        r, c = random.randrange(8), random.randrange(8)
        obs[r][c] = random.choice([x for x in ".wb" if x != obs[r][c]])   # one wrong square
        if match_moves(before, obs):                 # (rarely a different legal move fits exactly)
            continue
        hits, dist = match_moves_fuzzy(before, obs, tolerance=1)
        got, kind = resolve(hits)
        if got is None:
            ambiguous += 1
        elif (got.from_square, got.to_square) == (move.from_square, move.to_square):
            right += 1
        else:
            wrong += 1
print(f"one misread square: right {right}, left undecided {ambiguous}, WRONG {wrong}")
assert wrong == 0 and right > ambiguous
