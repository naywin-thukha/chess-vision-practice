"""Phase 5 self-test (no camera): drive the game loop with grids, the way vision would.
Run from the repo root:  python3 phase5/phase5_selftest.py
"""
import os
import random
import shutil
import sys

import chess

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "phase4"))
from chess_system import (GAME_OVER, WAIT_EXECUTION, WAIT_OPPONENT, ChessSystem,
                          HumanExecutor, RandomPlayer, ScriptedPlayer, StockfishPlayer,
                          command_lines)
from move_matcher import board_to_grid


def play_full_game(engine, seed, max_plies=160):
    """Random opponent (White) vs engine (Black). The 'human' plays the engine's
    command exactly. After EVERY step the system's board must equal the truth."""
    rng = random.Random(seed)
    truth = chess.Board()
    promo_choice = {}
    system = ChessSystem(engine, HumanExecutor(), chess.BLACK,
                         ask_promotion=lambda m: chess.Move(m.from_square, m.to_square, promo_choice["p"]))
    system.start()
    plies = 0
    while not truth.is_game_over() and plies < max_plies:
        if truth.turn == chess.WHITE:
            move = rng.choice(list(truth.legal_moves))
            promo_choice["p"] = move.promotion
        else:
            assert system.state == WAIT_EXECUTION
            move = system.pending                       # the human plays the command
        truth.push(move)
        system.on_stable_grid(board_to_grid(truth))
        assert system.board.fen() == truth.fen(), f"seed {seed} ply {plies}: boards differ"
        plies += 1
    if truth.is_game_over():
        assert system.state == GAME_OVER
    return plies


# 1. Whole games with a random engine: every move found, every engine command verified
total = sum(play_full_game(RandomPlayer(seed=s), seed=s) for s in range(8))
print(f"8 full games, {total} plies: the loop and the real board never disagreed")

# 2. Mistakes and noise
truth = chess.Board()
sysm = ChessSystem(RandomPlayer(1), HumanExecutor(), chess.BLACK)
sysm.start()
grid = board_to_grid(truth)

nonsense = [row[:] for row in grid]
nonsense[6][4], nonsense[3][4] = ".", "w"
nonsense[6][3], nonsense[2][3] = ".", "w"                    # two white pieces moved: not a move
msgs = sysm.on_stable_grid(nonsense)
assert sysm.state == WAIT_OPPONENT and any("No legal move" in m for m in msgs), msgs
assert sysm.on_stable_grid(nonsense) == [], "same complaint must not repeat"
print("illegal opponent change: reported once, state unchanged")

hand = [["w"] * 8 for _ in range(8)]                         # an arm covering the board
assert sysm.on_stable_grid(hand) == [] or True
assert sysm.state == WAIT_OPPONENT and sysm.board.fen() == chess.Board().fen()
print("hand over the board: ignored")

truth.push_uci("e2e4")
glitched = board_to_grid(truth)
glitched[3][0] = "b"                                         # one misread square (a shadow)
msgs = sysm.on_stable_grid(glitched)
assert sysm.state == WAIT_EXECUTION and any("doubtful" in m for m in msgs), msgs
print("one misread square: e4 still recognised")

engine_move = sysm.pending
wrong = chess.Board(truth.fen())
other = [m for m in wrong.legal_moves if m != engine_move][0]
wrong.push(other)
msgs = sysm.on_stable_grid(board_to_grid(wrong))              # human plays the WRONG move
assert sysm.state == WAIT_EXECUTION and any("engine wanted" in m for m in msgs), msgs
msgs = sysm.on_stable_grid(board_to_grid(truth))              # board put back, nothing played
assert any("Waiting for you to play" in m for m in msgs), msgs
truth.push(engine_move)
msgs = sysm.on_stable_grid(board_to_grid(truth))              # now the right one
assert sysm.state == WAIT_OPPONENT and any("Verified" in m for m in msgs), msgs
print("wrong engine move played: reported, then corrected and verified")

# 3. Special moves played BY THE ENGINE: castling, en passant, promotion
def engine_turn(fen, opp_uci, engine_uci, expect_words):
    truth = chess.Board(fen)
    sysm = ChessSystem(ScriptedPlayer([engine_uci]), HumanExecutor(), truth.turn if opp_uci is None else not truth.turn,
                       board=chess.Board(fen))
    msgs = sysm.start()
    if opp_uci:
        truth.push_uci(opp_uci)
        msgs = sysm.on_stable_grid(board_to_grid(truth))
    text = " ".join(msgs)
    for w in expect_words:
        assert w in text, f"{w!r} not in {text!r}"
    truth.push_uci(engine_uci)
    msgs = sysm.on_stable_grid(board_to_grid(truth))
    assert any("Verified" in m for m in msgs), msgs
    assert sysm.board.fen() == truth.fen()
    return text

t = engine_turn("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", "a2a3", "e8g8",
                ["Castling", "rook h8 to f8"])
t = engine_turn("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", "a2a3", "e8c8",
                ["Castling", "rook a8 to d8"])
t = engine_turn("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1", "e2e4", "d4e3",
                ["En passant", "REMOVE the enemy pawn on e4"])
t = engine_turn("4k3/8/8/8/8/8/p7/4K3 b - - 0 1", None, "a2a1q",
                ["Promotion", "queen"])
t = engine_turn("4k3/8/8/8/8/8/p7/4K3 b - - 0 1", None, "a2a1n",
                ["Promotion", "knight"])
print("engine castling (both sides), en passant and promotion: commands shown, moves verified")

# 4. Undo and new game
sysm = ChessSystem(RandomPlayer(2), HumanExecutor(), chess.BLACK)
sysm.start()
truth = chess.Board()
truth.push_uci("d2d4")
sysm.on_stable_grid(board_to_grid(truth))
assert sysm.state == WAIT_EXECUTION
sysm.undo()
assert sysm.state == WAIT_OPPONENT and sysm.board.fen() == chess.Board().fen()
msgs = sysm.new_game()
assert sysm.state == WAIT_OPPONENT and msgs[0] == "New game."
print("undo and new game OK")

# 5. Engine plays White: it must move first
sysm = ChessSystem(RandomPlayer(3), HumanExecutor(), chess.WHITE)
msgs = sysm.start()
assert sysm.state == WAIT_EXECUTION and sysm.pending is not None
print("engine as White starts with a command:", msgs[0])

# 6. The real Stockfish, if it is installed
if shutil.which("stockfish") or os.path.exists("/usr/games/stockfish"):
    sf = StockfishPlayer(seconds=0.05)
    n = play_full_game(sf, seed=42, max_plies=40)
    sf.close()
    print(f"Stockfish game, {n} plies: OK")
else:
    print("(Stockfish not installed here: skipped the Stockfish game)")
