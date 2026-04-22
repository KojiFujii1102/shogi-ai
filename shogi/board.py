"""Shogi board state and game logic."""
import copy
import numpy as np
from typing import List, Optional, Tuple, NamedTuple
from .pieces import (
    Piece, PieceType, BLACK, WHITE, NUM_PIECE_TYPES,
    piece_color, piece_type, is_promoted, promote, unpromote, make_piece
)

# Board is 9x9. row=0 is rank 1 (top for white), row=8 is rank 9 (bottom for black).
# col=0 is file 9 (left), col=8 is file 1 (right) in standard shogi notation.
# We use (row, col) internally.

class Move(NamedTuple):
    from_sq: Optional[Tuple[int,int]]  # None for drop
    to_sq: Tuple[int,int]
    promotion: bool = False
    drop_piece: Optional[int] = None   # PieceType for drops

    def is_drop(self) -> bool:
        return self.from_sq is None

    def __repr__(self):
        if self.is_drop():
            pt_names = ['P','L','N','S','G','B','R']
            return f"Drop({pt_names[self.drop_piece]}@{self.to_sq})"
        promo = '+' if self.promotion else ''
        return f"Move({self.from_sq}->{self.to_sq}{promo})"


# Initial board setup (row, col) -> Piece
def _initial_board():
    board = np.zeros((9, 9), dtype=np.int8)
    # White pieces (top, rows 0-2)
    back = [Piece.W_LANCE, Piece.W_KNIGHT, Piece.W_SILVER, Piece.W_GOLD,
            Piece.W_KING, Piece.W_GOLD, Piece.W_SILVER, Piece.W_KNIGHT, Piece.W_LANCE]
    for c, p in enumerate(back):
        board[0][c] = p
    board[1][1] = Piece.W_ROOK
    board[1][7] = Piece.W_BISHOP
    for c in range(9):
        board[2][c] = Piece.W_PAWN
    # Black pieces (bottom, rows 6-8)
    for c, p in enumerate(back):
        board[8][c] = p - 14  # black version
    board[8][4] = Piece.B_KING
    board[7][1] = Piece.B_BISHOP
    board[7][7] = Piece.B_ROOK
    for c in range(9):
        board[6][c] = Piece.B_PAWN
    return board


class Board:
    def __init__(self):
        self.squares = _initial_board()
        # hand[color][piece_type] = count
        self.hand = [[0] * NUM_PIECE_TYPES, [0] * NUM_PIECE_TYPES]
        self.side_to_move = BLACK
        self.move_count = 1
        self._history = []  # list of (squares_copy, hand_copy, move)

    def copy(self) -> 'Board':
        b = Board.__new__(Board)
        b.squares = self.squares.copy()
        b.hand = [self.hand[0][:], self.hand[1][:]]
        b.side_to_move = self.side_to_move
        b.move_count = self.move_count
        b._history = []
        return b

    def piece_at(self, row: int, col: int) -> int:
        return int(self.squares[row][col])

    def _in_promotion_zone(self, row: int, color: int) -> bool:
        if color == BLACK:
            return row <= 2
        else:
            return row >= 6

    def _must_promote(self, piece: int, to_row: int) -> bool:
        """Some pieces must promote or they'd be stuck."""
        color = piece_color(piece)
        pt = piece_type(piece)
        if color == BLACK:
            if pt == PieceType.PAWN and to_row == 0: return True
            if pt == PieceType.LANCE and to_row == 0: return True
            if pt == PieceType.KNIGHT and to_row <= 1: return True
        else:
            if pt == PieceType.PAWN and to_row == 8: return True
            if pt == PieceType.LANCE and to_row == 8: return True
            if pt == PieceType.KNIGHT and to_row >= 7: return True
        return False

    def apply_move(self, move: Move) -> 'Board':
        """Return new board after applying move (immutable style)."""
        b = self.copy()
        b._history = []

        color = b.side_to_move
        opp = 1 - color

        if move.is_drop():
            pt = move.drop_piece
            b.hand[color][pt] -= 1
            p = make_piece(color, pt, promoted=False)
            r, c = move.to_sq
            b.squares[r][c] = p
        else:
            fr, fc = move.from_sq
            tr, tc = move.to_sq
            p = b.squares[fr][fc]
            captured = b.squares[tr][tc]
            if captured != Piece.EMPTY:
                cap_base = piece_type(unpromote(captured))
                if cap_base >= 0 and cap_base < NUM_PIECE_TYPES:
                    b.hand[color][cap_base] += 1
            b.squares[fr][fc] = Piece.EMPTY
            if move.promotion:
                p = promote(p)
            b.squares[tr][tc] = p

        b.side_to_move = opp
        b.move_count += 1
        return b

    def king_sq(self, color: int) -> Optional[Tuple[int,int]]:
        king = Piece.B_KING if color == BLACK else Piece.W_KING
        pos = np.argwhere(self.squares == king)
        if len(pos) == 0:
            return None
        return (int(pos[0][0]), int(pos[0][1]))

    def is_in_check(self, color: int) -> bool:
        ksq = self.king_sq(color)
        if ksq is None:
            return True
        opp = 1 - color
        # Generate all opponent attack squares
        from .move_gen import generate_pseudo_moves
        for mv in generate_pseudo_moves(self, opp):
            if not mv.is_drop() and mv.to_sq == ksq:
                return True
        return False

    def is_game_over(self) -> Tuple[bool, Optional[int]]:
        """Returns (done, winner). winner=None if not done."""
        from .move_gen import generate_legal_moves
        moves = generate_legal_moves(self)
        if not moves:
            # current side has no moves -> loses
            winner = 1 - self.side_to_move
            return True, winner
        if self.move_count > 512:
            return True, None  # draw by repetition / max moves
        return False, None

    def __repr__(self):
        lines = []
        for r in range(9):
            row = []
            for c in range(9):
                p = self.squares[r][c]
                if p == Piece.EMPTY:
                    row.append('・')
                elif piece_color(p) == BLACK:
                    from .pieces import PIECE_CHAR
                    row.append(PIECE_CHAR.get(p, '?'))
                else:
                    from .pieces import PIECE_CHAR
                    row.append(PIECE_CHAR.get(p, '?'))
            lines.append(' '.join(row))
        return '\n'.join(lines)
