"""Shogi piece definitions."""
from enum import IntEnum

class Piece(IntEnum):
    EMPTY = 0
    # 先手 (Black / Sente, moves up)
    B_PAWN   = 1
    B_LANCE  = 2
    B_KNIGHT = 3
    B_SILVER = 4
    B_GOLD   = 5
    B_BISHOP = 6
    B_ROOK   = 7
    B_KING   = 8
    # promoted
    B_PRO_PAWN   = 9
    B_PRO_LANCE  = 10
    B_PRO_KNIGHT = 11
    B_PRO_SILVER = 12
    B_HORSE      = 13  # promoted bishop
    B_DRAGON     = 14  # promoted rook
    # 後手 (White / Gote, moves down)
    W_PAWN   = 15
    W_LANCE  = 16
    W_KNIGHT = 17
    W_SILVER = 18
    W_GOLD   = 19
    W_BISHOP = 20
    W_ROOK   = 21
    W_KING   = 22
    W_PRO_PAWN   = 23
    W_PRO_LANCE  = 24
    W_PRO_KNIGHT = 25
    W_PRO_SILVER = 26
    W_HORSE      = 27
    W_DRAGON     = 28

BLACK = 0
WHITE = 1

# Piece types (color-independent), used for hand pieces
class PieceType(IntEnum):
    PAWN   = 0
    LANCE  = 1
    KNIGHT = 2
    SILVER = 3
    GOLD   = 4
    BISHOP = 5
    ROOK   = 6
    KING   = 7

NUM_PIECE_TYPES = 7  # droppable types (no king)

def piece_color(p: int) -> int:
    if 1 <= p <= 14:
        return BLACK
    if 15 <= p <= 28:
        return WHITE
    return -1

def piece_type(p: int) -> int:
    """Return PieceType (color-independent base type)."""
    if p == Piece.EMPTY:
        return -1
    if p >= 15:
        p -= 14
    # now 1..14 for black pieces
    if p == 1: return PieceType.PAWN
    if p == 2: return PieceType.LANCE
    if p == 3: return PieceType.KNIGHT
    if p == 4: return PieceType.SILVER
    if p == 5: return PieceType.GOLD
    if p == 6: return PieceType.BISHOP
    if p == 7: return PieceType.ROOK
    if p == 8: return PieceType.KING
    # promoted pieces -> base type
    if p == 9:  return PieceType.PAWN
    if p == 10: return PieceType.LANCE
    if p == 11: return PieceType.KNIGHT
    if p == 12: return PieceType.SILVER
    if p == 13: return PieceType.BISHOP
    if p == 14: return PieceType.ROOK
    return -1

def is_promoted(p: int) -> bool:
    if p == Piece.EMPTY: return False
    base = p if p <= 14 else p - 14
    return base in (9, 10, 11, 12, 13, 14)

def promote(p: int) -> int:
    """Return promoted version of piece."""
    offset = 0 if p <= 14 else 14
    base = p - offset
    promo_map = {1:9, 2:10, 3:11, 4:12, 6:13, 7:14}
    return promo_map.get(base, base) + offset

def unpromote(p: int) -> int:
    """Return unpromoted (captured) version."""
    if p == Piece.EMPTY: return p
    offset = 0 if p <= 14 else 14
    base = p - offset
    unpromo_map = {9:1, 10:2, 11:3, 12:4, 13:6, 14:7}
    return unpromo_map.get(base, base) + offset

def make_piece(color: int, pt: int, promoted: bool = False) -> int:
    """Create a Piece from color + PieceType."""
    base_map = {
        PieceType.PAWN: 1, PieceType.LANCE: 2, PieceType.KNIGHT: 3,
        PieceType.SILVER: 4, PieceType.GOLD: 5, PieceType.BISHOP: 6,
        PieceType.ROOK: 7, PieceType.KING: 8,
    }
    p = base_map[pt]
    if promoted:
        promo = {1:9, 2:10, 3:11, 4:12, 6:13, 7:14}
        p = promo.get(p, p)
    if color == WHITE:
        p += 14
    return p

PIECE_CHAR = {
    Piece.EMPTY: '・',
    Piece.B_PAWN: '歩', Piece.B_LANCE: '香', Piece.B_KNIGHT: '桂',
    Piece.B_SILVER: '銀', Piece.B_GOLD: '金', Piece.B_BISHOP: '角',
    Piece.B_ROOK: '飛', Piece.B_KING: '王',
    Piece.B_PRO_PAWN: 'と', Piece.B_PRO_LANCE: '杏', Piece.B_PRO_KNIGHT: '圭',
    Piece.B_PRO_SILVER: '全', Piece.B_HORSE: '馬', Piece.B_DRAGON: '龍',
    Piece.W_PAWN: 'v歩', Piece.W_LANCE: 'v香', Piece.W_KNIGHT: 'v桂',
    Piece.W_SILVER: 'v銀', Piece.W_GOLD: 'v金', Piece.W_BISHOP: 'v角',
    Piece.W_ROOK: 'v飛', Piece.W_KING: 'v玉',
    Piece.W_PRO_PAWN: 'vと', Piece.W_PRO_LANCE: 'v杏', Piece.W_PRO_KNIGHT: 'v圭',
    Piece.W_PRO_SILVER: 'v全', Piece.W_HORSE: 'v馬', Piece.W_DRAGON: 'v龍',
}
