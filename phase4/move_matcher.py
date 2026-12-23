"""Phase 4 (part 2): the GAME side. Matches what the camera saw to a legal move.
This module owns python-chess. The vision code (board_reader, motion) never imports chess.

Idea: don't guess the move from pixels. For every legal move, compute the occupancy
grid that move WOULD produce, and pick the move whose grid equals the observed one."""
import chess


def board_to_grid(board):
    """python-chess board -> 8x8 of '.', 'w', 'b'. Row 0 is rank 8 (White at the bottom),
    the same layout the vision code produces."""
    grid = []
    for row in range(8):
        rank = 7 - row
        line = []
        for file_ in range(8):
            piece = board.piece_at(chess.square(file_, rank))
            line.append("." if piece is None else ("w" if piece.color == chess.WHITE else "b"))
        grid.append(line)
    return grid


def match_moves(board, observed):
    """All legal moves whose resulting grid equals the observed grid."""
    hits = []
    for move in board.legal_moves:
        board.push(move)
        same = board_to_grid(board) == observed
        board.pop()
        if same:
            hits.append(move)
    return hits


def grid_distance(a, b):
    """Number of squares where two grids differ."""
    return sum(a[r][c] != b[r][c] for r in range(8) for c in range(8))


def match_moves_fuzzy(board, observed, tolerance=1):
    """Fallback when no legal move matches EXACTLY (one square was misread, for example
    because of a shadow). Returns (moves, distance): the legal moves whose expected grid
    is closest to the observation, if that is within `tolerance` squares.
    The caller should only trust it when exactly one move is returned."""
    scored = []
    for move in board.legal_moves:
        board.push(move)
        scored.append((grid_distance(board_to_grid(board), observed), move))
        board.pop()
    if not scored:
        return [], 99
    best = min(d for d, _ in scored)
    if best > tolerance:
        return [], best
    return [m for d, m in scored if d == best], best


def resolve(hits):
    """Turn the list of matches into (move, kind).
    kind: 'one' (exactly one match), 'promotion' (4 matches that differ only in the
    promotion piece: vision can't tell, so default to queen), 'none', or 'many'."""
    if not hits:
        return None, "none"
    if len(hits) == 1:
        return hits[0], "one"
    same_squares = {(m.from_square, m.to_square) for m in hits}
    if len(same_squares) == 1 and all(m.promotion for m in hits):
        queen = [m for m in hits if m.promotion == chess.QUEEN][0]
        return queen, "promotion"
    return None, "many"


def with_promotion(move, piece_letter):
    """Same move, different promotion piece ('q', 'r', 'b' or 'n')."""
    piece = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}[piece_letter]
    return chess.Move(move.from_square, move.to_square, promotion=piece)
