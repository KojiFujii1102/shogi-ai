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

    # Piece planes (0-27)
    for r in range(9):
        for c in range(9):
            p = board.piece_at(r, c)
            if p != Piece.EMPTY:
                idx = _piece_plane(p)
                if idx >= 0:
                    planes[idx, r, c] = 1.0

    # Side to move (plane 28)
    if board.side_to_move == BLACK:
        planes[28, :, :] = 1.0

    # Hand planes (29-42): black hand 29-35, white hand 36-42
    max_counts = [18, 4, 4, 4, 4, 2, 2]  # pawn, lance, knight, silver, gold, bishop, rook
    for color in (BLACK, WHITE):
        offset = 29 + color * NUM_PIECE_TYPES
        for pt in range(NUM_PIECE_TYPES):
            count = board.hand[color][pt]
            planes[offset + pt, :, :] = count / max(max_counts[pt], 1)

    # Repetition plane (43): normalized repetition count for 千日手 detection
    rep = board.current_repetition_count()
    planes[43, :, :] = min(rep - 1, 3) / 3.0

    return torch.tensor(planes, dtype=torch.float32, device=device)


# ---- Move <-> Action index ----
# Board moves: encoded as (from_flat * 81 * 2 + to_flat * 2 + promo)
# Drop moves: encoded as BOARD_MOVE_TOTAL + pt * 81 + to_flat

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
    """Map action index back to a legal move (O(1) dict lookup)."""
    action_map = {move_to_action(mv, board): mv for mv in legal_moves}
    return action_map.get(action)


def moves_to_policy_mask(legal_moves: List[Move], board: Board) -> np.ndarray:
    """Return boolean mask of shape (ACTION_SIZE,) for legal moves."""
    mask = np.zeros(_ACTION_SIZE_ACTUAL, dtype=np.float32)
    for mv in legal_moves:
        idx = move_to_action(mv, board)
        if 0 <= idx < _ACTION_SIZE_ACTUAL:
            mask[idx] = 1.0
    return mask
