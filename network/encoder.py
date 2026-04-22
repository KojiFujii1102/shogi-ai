"""Convert Board state to neural network input tensor, and Move to action index."""
import numpy as np
import torch
from typing import List, Optional
from ..shogi.board import Board, Move
from ..shogi.pieces import (
    Piece, PieceType, BLACK, WHITE, NUM_PIECE_TYPES,
    piece_color, piece_type, is_promoted
)
from .model import STATE_CHANNELS, ACTION_SIZE

# Piece -> plane index (0..13 for black, 14..27 for white)
def _piece_plane(p: int) -> int:
    if p <= 0:
        return -1
    if p <= 14:
        return p - 1       # 0..13
    else:
        return p - 15 + 14 # 14..27


def board_to_tensor(board: Board, device='cpu') -> torch.Tensor:
    """Return (STATE_CHANNELS, 9, 9) tensor."""
    planes = np.zeros((STATE_CHANNELS, 9, 9), dtype=np.float32)

    # Piece planes
    for r in range(9):
        for c in range(9):
            p = board.piece_at(r, c)
            if p != Piece.EMPTY:
                idx = _piece_plane(p)
                if idx >= 0:
                    planes[idx, r, c] = 1.0

    # Hand planes (planes 29..42)
    # black hand: 29..35, white hand: 36..42
    for color in (BLACK, WHITE):
        offset = 29 + color * NUM_PIECE_TYPES
        max_counts = [18, 4, 4, 4, 4, 2, 2]  # pawn, lance, knight, silver, gold, bishop, rook
        for pt in range(NUM_PIECE_TYPES):
            count = board.hand[color][pt]
            planes[offset + pt, :, :] = count / max(max_counts[pt], 1)

    # Side to move (plane 28)
    if board.side_to_move == BLACK:
        planes[28, :, :] = 1.0

    return torch.tensor(planes, dtype=torch.float32, device=device)


# ---- Move <-> Action index ----
# Board moves: (from_sq, to_sq, promo) encoded as:
#   direction * 9*9 + from_sq_flat, where direction is 0..26 (27 possible move directions)
#   Directions: 8 orthogonal/diagonal steps + slides, encoded as (dr, dc) index

# 27 "move plane" labels: 0..7 step, 8..15 slide, 16..23 step+promo, 24..25 knight
DIRECTIONS = [
    (-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1),   # 0-7: single step
    (-2,-1),(-2,1),  # 8-9: knight moves (black)
    (2,-1),(2,1),    # 10-11: knight moves (white)
]
# Sliding: encode as dist 1..8 per direction (8 dirs * 8 = 64 planes), but that's complex.
# Simpler: we encode (from_sq * 81 + to_sq) * 2 + promo for board moves
# and 81*81*2 + pt*81 + to_sq for drops

BOARD_MOVES_BASE = 0
BOARD_MOVE_TOTAL = 81 * 81 * 2
DROP_BASE = BOARD_MOVE_TOTAL
# total = 81*81*2 + 7*81 = 13122 + 567 = 13689
_ACTION_SIZE_ACTUAL = BOARD_MOVE_TOTAL + 7 * 81


def move_to_action(move: Move, board: Board) -> int:
    if move.is_drop():
        pt = move.drop_piece
        assert pt is not None
        r, c = move.to_sq
        to_flat = r * 9 + c
        return DROP_BASE + pt * 81 + to_flat
    else:
        assert move.from_sq is not None
        fr, fc = move.from_sq
        tr, tc = move.to_sq
        from_flat = fr * 9 + fc
        to_flat = tr * 9 + tc
        promo = 1 if move.promotion else 0
        return from_flat * 81 * 2 + to_flat * 2 + promo


def action_to_move(action: int, board: Board, legal_moves: List[Move]) -> Optional[Move]:
    """Map action index back to a legal move."""
    for mv in legal_moves:
        if move_to_action(mv, board) == action:
            return mv
    return None


def moves_to_policy_mask(legal_moves: List[Move], board: Board) -> np.ndarray:
    """Return boolean mask of shape (ACTION_SIZE,) for legal moves."""
    mask = np.zeros(_ACTION_SIZE_ACTUAL, dtype=np.float32)
    for mv in legal_moves:
        idx = move_to_action(mv, board)
        if 0 <= idx < _ACTION_SIZE_ACTUAL:
            mask[idx] = 1.0
    return mask
