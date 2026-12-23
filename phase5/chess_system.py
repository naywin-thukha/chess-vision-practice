"""Phase 5: the game loop, as a state machine with NO camera code in it.

    vision (grid of '.', 'w', 'b')  ->  ChessSystem  ->  messages + a pending command
                                          |  owns python-chess (the rules)
                                          |  asks an engine player for the reply
                                          |  hands the command to an executor

The executor is the only thing that changes when the arm arrives:
HumanExecutor shows the command, ArmExecutor will send it to the arm.

States
  WAIT_OPPONENT   waiting for the other player's move to appear on the board
  WAIT_EXECUTION  the engine has chosen a move; waiting until it is played on the board
  GAME_OVER
"""
import os
import random
import sys

import chess
import chess.engine

HERE = os.path.dirname(__file__)
for p in ("phase2", "phase4", "engine"):
    sys.path.insert(0, os.path.join(HERE, "..", p))
from motion import changed_squares
from move_matcher import (board_to_grid, grid_distance, match_moves,
                          match_moves_fuzzy, resolve)

WAIT_OPPONENT, WAIT_EXECUTION, GAME_OVER = "WAIT_OPPONENT", "WAIT_EXECUTION", "GAME_OVER"
PIECE_NAMES = {chess.QUEEN: "queen", chess.ROOK: "rook", chess.BISHOP: "bishop", chess.KNIGHT: "knight"}


# ------------------------------------------------------------------ engine players
class StockfishPlayer:
    """The engine module: the only place that talks to Stockfish."""

    def __init__(self, path=None, seconds=0.5, level=None):
        from engine_test import find_stockfish
        self.engine = chess.engine.SimpleEngine.popen_uci(find_stockfish(path))
        self.seconds = seconds
        if level is not None:                      # 0 (weakest) .. 20 (strongest)
            self.engine.configure({"Skill Level": int(level)})

    def best_move(self, board):
        return self.engine.play(board, chess.engine.Limit(time=self.seconds)).move

    def close(self):
        self.engine.quit()


class RandomPlayer:
    """Plays random legal moves. For tests, or to try the loop without Stockfish."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def best_move(self, board):
        return self.rng.choice(list(board.legal_moves))

    def close(self):
        pass


class ScriptedPlayer:
    """Plays a fixed list of UCI moves. For tests of special moves."""

    def __init__(self, ucis):
        self.ucis = list(ucis)

    def best_move(self, board):
        move = chess.Move.from_uci(self.ucis.pop(0))
        assert move in board.legal_moves, f"scripted move {move} is not legal"
        return move

    def close(self):
        pass


# ------------------------------------------------------------------ the command
def command_lines(board, move):
    """Human-readable instructions for playing `move` on the real board."""
    f, t = chess.square_name(move.from_square), chess.square_name(move.to_square)
    head = f"Engine move: {move.uci()}  ({board.san(move)})"
    if board.is_castling(move):
        rank = chess.square_rank(move.to_square) + 1
        kingside = chess.square_file(move.to_square) == 6
        rf, rt = (f"h{rank}", f"f{rank}") if kingside else (f"a{rank}", f"d{rank}")
        how = f"Castling: move the king {f} to {t}, and the rook {rf} to {rt}."
    elif board.is_en_passant(move):
        victim = chess.square_name(chess.square(chess.square_file(move.to_square),
                                                chess.square_rank(move.from_square)))
        how = f"En passant: move the pawn {f} to {t}, and REMOVE the enemy pawn on {victim}."
    elif board.is_capture(move):
        how = f"Capture: remove the piece on {t}, then move {f} to {t}."
    else:
        how = f"Move {f} to {t}."
    lines = [head, how]
    if move.promotion:
        lines.append(f"Promotion: replace the pawn on {t} with a {PIECE_NAMES[move.promotion]}.")
    return lines


class HumanExecutor:
    """A person plays the engine's move: just show the instructions."""

    def execute(self, board, move):
        return command_lines(board, move)


class ArmExecutor:
    """The robot arm will replace the human here. The game loop does not change."""

    def execute(self, board, move):
        raise NotImplementedError("send move.uci() to the arm controller here")


# ------------------------------------------------------------------ the state machine
class ChessSystem:
    def __init__(self, engine, executor, engine_color=chess.BLACK, board=None,
                 ask_promotion=None, tolerance=1):
        self.engine, self.executor = engine, executor
        self.engine_color = engine_color
        self.board = board or chess.Board()
        self.ask_promotion = ask_promotion          # callable(move) -> move, or None = queen
        self.tolerance = tolerance                  # squares the camera may misread
        self.state = WAIT_OPPONENT
        self.pending = None                         # the engine's chosen, not yet played move
        self.status = ""
        self._last = None                           # last message, to avoid repeating it

    # ---- helpers
    def _say(self, out, text):
        if text != self._last:
            out.append(text)
            self._last = text

    def _who(self, color):
        return "White" if color == chess.WHITE else "Black"

    def _next(self, out):
        """After a move is accepted: game over? engine's turn? opponent's turn?"""
        self._last = None
        self.pending = None
        if self.board.is_game_over():
            self.state = GAME_OVER
            self.status = "Game over " + self.board.result()
            out.append(f"Game over: {self.board.result()} ({self.board.outcome().termination.name.lower()})")
        elif self.board.turn == self.engine_color:
            self.pending = self.engine.best_move(self.board)
            self.state = WAIT_EXECUTION
            self.status = f"Play {self.pending.uci()}"
            out.extend(self.executor.execute(self.board, self.pending))
        else:
            self.state = WAIT_OPPONENT
            self.status = f"{self._who(self.board.turn)} to move"

    # ---- public
    def start(self):
        out = []
        self._next(out)
        if self.state == WAIT_OPPONENT:
            out.append("Waiting for the opponent's move.")
        return out

    def new_game(self):
        self.board = chess.Board()
        self.state, self._last = WAIT_OPPONENT, None
        return ["New game."] + self.start()

    def undo(self):
        """Take back the last accepted move (and any pending engine command)."""
        out = []
        if self.board.move_stack:
            out.append(f"Undid {self.board.pop().uci()}. Fix the real board to match.")
        self.state, self._last = WAIT_OPPONENT, None
        self._next(out)
        return out

    def on_stable_grid(self, grid):
        """Call this every time vision reports a still board. Returns new messages."""
        out = []
        if self.state == GAME_OVER:
            return out
        if self.state == WAIT_OPPONENT:
            self._opponent_turn(grid, out)
        else:
            self._verify_execution(grid, out)
        return out

    # ---- the two waiting states
    def _opponent_turn(self, grid, out):
        changes = changed_squares(board_to_grid(self.board), grid)
        if not changes:
            self.status = f"{self._who(self.board.turn)} to move"
            return
        if len(changes) == 1 or len(changes) > 5:
            self.status = "waiting (hand in the way?)"
            self._say(out, f"Waiting: {len(changes)} squares differ, probably a hand or a lifted piece.")
            return
        move, kind = resolve(match_moves(self.board, grid))
        note = ""
        if kind == "none":                          # maybe ONE square was misread
            move, kind = resolve(match_moves_fuzzy(self.board, grid, self.tolerance)[0])
            note = " (one square looked doubtful)"
        if kind == "none":
            self.status = "ILLEGAL: fix the board"
            squares = ", ".join(s for s, _, _ in changes)
            self._say(out, f"No legal move matches the change on {squares}. Put the board back or fix it.")
        elif kind == "many":
            self.status = "several moves match"
            self._say(out, "Several moves match this change.")
        else:
            if kind == "promotion" and self.ask_promotion:
                move = self.ask_promotion(move)
            mover = self._who(self.board.turn)
            san = self.board.san(move)
            self.board.push(move)
            out.append(f"{mover} played {san} ({move.uci()}){note}")
            self._next(out)

    def _verify_execution(self, grid, out):
        now = board_to_grid(self.board)
        after = self.board.copy()
        after.push(self.pending)
        expected = board_to_grid(after)
        d_after, d_now = grid_distance(grid, expected), grid_distance(grid, now)
        good = d_after == 0 or (d_after <= self.tolerance and d_now >= 2 and d_now > d_after)
        if good:
            san = self.board.san(self.pending)
            self.board.push(self.pending)
            out.append(f"Verified: {san} is on the board." + ("" if d_after == 0 else " (one square looked doubtful)"))
            self._next(out)
        elif d_now <= self.tolerance:
            self.status = f"Play {self.pending.uci()}"
            self._say(out, f"Waiting for you to play {self.pending.uci()}.")
        elif len(changed_squares(now, grid)) > 6:
            self.status = "waiting (hand in the way?)"
        else:
            hits = match_moves(self.board, grid)
            if hits:
                text = f"You played {self.board.san(hits[0])} but the engine wanted {self.board.san(self.pending)}."
            else:
                diffs = ", ".join(f"{s} (expected {'empty' if e == '.' else e}, saw {'empty' if n == '.' else n})"
                                  for s, e, n in changed_squares(expected, grid))
                text = f"The board is not right yet: {diffs}."
            self.status = "WRONG: fix the board"
            self._say(out, text + f" Needed: {self.pending.uci()}.")
