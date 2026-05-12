"""Legal move generation for Shogi."""
from typing import List, TYPE_CHECKING
from .pieces import (
    Piece, PieceType, BLACK, WHITE, NUM_PIECE_TYPES,
    piece_color, piece_type, is_promoted, make_piece
)
from .board import Move

if TYPE_CHECKING:
    from .board import Board


def _in_bounds(r: int, c: int) -> bool:
    return 0 <= r < 9 and 0 <= c < 9


def _slide(board: 'Board', color: int, r: int, c: int, dr: int, dc: int, moves: list):
    nr, nc = r + dr, c + dc
    while _in_bounds(nr, nc):
        target = board.piece_at(nr, nc)
        if target == Piece.EMPTY:
            moves.append(((r, c), (nr, nc)))
        elif piece_color(target) != color:
            moves.append(((r, c), (nr, nc)))
            break
        else:
            break
        nr += dr
        nc += dc


def _step(board: 'Board', color: int, r: int, c: int, dr: int, dc: int, moves: list):
    nr, nc = r + dr, c + dc
    if not _in_bounds(nr, nc):
        return
    target = board.piece_at(nr, nc)
    if target == Piece.EMPTY or piece_color(target) != color:
        moves.append(((r, c), (nr, nc)))


def generate_pseudo_moves(board: 'Board', color: int) -> List[Move]:
    """Generate pseudo-legal moves (ignoring check) for color."""
    raw = []
    d = -1 if color == BLACK else 1  # forward direction

    for r in range(9):
        for c in range(9):
            p = board.piece_at(r, c)
            if p == Piece.EMPTY or piece_color(p) != color:
                continue
            pt = piece_type(p)
            prom = is_promoted(p)

            # Gold-like moves (used by gold, promoted pawn/lance/knight/silver)
            gold_like = (
                pt == PieceType.GOLD or
                (prom and pt in (PieceType.PAWN, PieceType.LANCE, PieceType.KNIGHT, PieceType.SILVER))
            )

            if pt == PieceType.PAWN and not prom:
                _step(board, color, r, c, d, 0, raw)

            elif pt == PieceType.LANCE and not prom:
                _slide(board, color, r, c, d, 0, raw)

            elif pt == PieceType.KNIGHT and not prom:
                for dc in (-1, 1):
                    _step(board, color, r, c, 2*d, dc, raw)

            elif pt == PieceType.SILVER and not prom:
                for dr, dc in [(d,-1),(d,0),(d,1),(-d,-1),(-d,1)]:
                    _step(board, color, r, c, dr, dc, raw)

            elif gold_like or pt == PieceType.KING:
                dirs = [(d,-1),(d,0),(d,1),(0,-1),(0,1),(-d,0)]
                if pt == PieceType.KING:
                    dirs = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
                for dr, dc in dirs:
                    _step(board, color, r, c, dr, dc, raw)

            elif pt == PieceType.BISHOP:
                for dr, dc in [(-1,-1),(-1,1),(1,-1),(1,1)]:
                    _slide(board, color, r, c, dr, dc, raw)
                if prom:  # horse: also orthogonal steps
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        _step(board, color, r, c, dr, dc, raw)

            elif pt == PieceType.ROOK:
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    _slide(board, color, r, c, dr, dc, raw)
                if prom:  # dragon: also diagonal steps
                    for dr, dc in [(-1,-1),(-1,1),(1,-1),(1,1)]:
                        _step(board, color, r, c, dr, dc, raw)

    # Expand with promotion options
    moves = []
    for (fr, fc), (tr, tc) in raw:
        p = board.piece_at(fr, fc)
        pt = piece_type(p)
        can_promote = (
            not is_promoted(p) and
            pt != PieceType.KING and
            pt != PieceType.GOLD and
            (board._in_promotion_zone(fr, color) or board._in_promotion_zone(tr, color))
        )
        must_promote = board._must_promote(p, tr)

        if must_promote:
            moves.append(Move((fr,fc), (tr,tc), promotion=True))
        elif can_promote:
            moves.append(Move((fr,fc), (tr,tc), promotion=True))
            moves.append(Move((fr,fc), (tr,tc), promotion=False))
        else:
            moves.append(Move((fr,fc), (tr,tc), promotion=False))

    # Drop moves
    occupied = set()
    pawn_cols = {color: set()}
    for r in range(9):
        for c in range(9):
            p = board.piece_at(r, c)
            if p != Piece.EMPTY:
                occupied.add((r, c))
                if piece_type(p) == PieceType.PAWN and piece_color(p) == color:
                    pawn_cols[color].add(c)

    for pt in range(NUM_PIECE_TYPES):
        if board.hand[color][pt] == 0:
            continue
        for r in range(9):
            for c in range(9):
                if (r, c) in occupied:
                    continue
                # Pawn/Lance can't drop on last rank; Knight on last 2
                if color == BLACK:
                    if pt == PieceType.PAWN and r == 0: continue
                    if pt == PieceType.LANCE and r == 0: continue
                    if pt == PieceType.KNIGHT and r <= 1: continue
                else:
                    if pt == PieceType.PAWN and r == 8: continue
                    if pt == PieceType.LANCE and r == 8: continue
                    if pt == PieceType.KNIGHT and r >= 7: continue
                # Nifu: can't drop pawn in col that already has pawn
                if pt == PieceType.PAWN and c in pawn_cols[color]:
                    continue
                moves.append(Move(None, (r, c), drop_piece=pt))

    return moves


def generate_legal_moves(board: 'Board', _uchifuzume_check: bool = True) -> List[Move]:
    """Generate strictly legal moves (no leaving own king in check)."""
    color = board.side_to_move
    pseudo = generate_pseudo_moves(board, color)
    legal = []
    for mv in pseudo:
        new_board = board.apply_move(mv, track_repetitions=False)
        if not new_board.is_in_check(color):
            # Uchifuzume check: can't drop pawn to give checkmate
            # 再帰は1段階のみ(_uchifuzume_check=False で無効化)して無限再帰を防ぐ
            if _uchifuzume_check and mv.is_drop() and mv.drop_piece == PieceType.PAWN:
                opp = 1 - color
                if new_board.is_in_check(opp):
                    opp_moves = generate_legal_moves(new_board, _uchifuzume_check=False)
                    if not opp_moves:
                        continue  # uchifuzume - illegal
            legal.append(mv)
    return legal
