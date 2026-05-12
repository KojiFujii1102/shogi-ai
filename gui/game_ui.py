"""pygame GUI for Shogi."""
import sys
import threading
import pygame
import numpy as np
from typing import Optional, Tuple, List
from ..shogi.board import Board, Move
from ..shogi.pieces import (
    Piece, PieceType, BLACK, WHITE, NUM_PIECE_TYPES,
    piece_color, piece_type, is_promoted, make_piece
)
from ..shogi.move_gen import generate_legal_moves

# Colors
BG_COLOR      = (230, 190, 120)
GRID_COLOR    = (80, 50, 20)
HIGHLIGHT_SQ  = (100, 200, 100, 160)
LEGAL_DOT     = (80, 160, 80)
SELECT_COLOR  = (50, 150, 255)
BLACK_PIECE   = (20, 20, 20)
WHITE_PIECE   = (240, 240, 240)
WHITE_OUTLINE = (60, 60, 60)
PANEL_BG      = (200, 160, 90)
CHECK_COLOR   = (220, 50, 50)
STATUS_BG     = (50, 50, 50)
STATUS_FG     = (255, 255, 255)
BUTTON_COLOR  = (80, 120, 200)
BUTTON_HOVER  = (100, 150, 230)
BUTTON_TEXT   = (255, 255, 255)

PIECE_KANJI = {
    Piece.B_PAWN:       '歩', Piece.B_LANCE:  '香', Piece.B_KNIGHT:     '桂',
    Piece.B_SILVER:     '銀', Piece.B_GOLD:   '金', Piece.B_BISHOP:     '角',
    Piece.B_ROOK:       '飛', Piece.B_KING:   '王',
    Piece.B_PRO_PAWN:   'と', Piece.B_PRO_LANCE: '杏', Piece.B_PRO_KNIGHT: '圭',
    Piece.B_PRO_SILVER: '全', Piece.B_HORSE:  '馬', Piece.B_DRAGON:     '龍',
    Piece.W_PAWN:       '歩', Piece.W_LANCE:  '香', Piece.W_KNIGHT:     '桂',
    Piece.W_SILVER:     '銀', Piece.W_GOLD:   '金', Piece.W_BISHOP:     '角',
    Piece.W_ROOK:       '飛', Piece.W_KING:   '玉',
    Piece.W_PRO_PAWN:   'と', Piece.W_PRO_LANCE: '杏', Piece.W_PRO_KNIGHT: '圭',
    Piece.W_PRO_SILVER: '全', Piece.W_HORSE:  '馬', Piece.W_DRAGON:     '龍',
}
HAND_LABELS = ['歩', '香', '桂', '銀', '金', '角', '飛']

CELL  = 64   # cell size in pixels
PANEL = 140  # hand panel width
TOP   = 60   # top margin for status bar
BOARD_W = CELL * 9
BOARD_H = CELL * 9
WIN_W = PANEL + BOARD_W + PANEL
WIN_H = TOP + BOARD_H + 40  # bottom margin

AI_MOVE_EVENT = pygame.USEREVENT + 1


class ShogiGUI:
    def __init__(self, human_color: int = BLACK):
        pygame.init()
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption('AI将棋 - AlphaZero MCTS')
        self.clock = pygame.time.Clock()

        # Fonts
        try:
            font_path = None
            for fp in [
                'C:/Windows/Fonts/msgothic.ttc',
                'C:/Windows/Fonts/meiryo.ttc',
                'C:/Windows/Fonts/YuGothM.ttc',
            ]:
                import os
                if os.path.exists(fp):
                    font_path = fp
                    break
            self.font_lg = pygame.font.Font(font_path, 36)
            self.font_md = pygame.font.Font(font_path, 22)
            self.font_sm = pygame.font.Font(font_path, 16)
        except Exception:
            self.font_lg = pygame.font.SysFont('Arial', 36)
            self.font_md = pygame.font.SysFont('Arial', 22)
            self.font_sm = pygame.font.SysFont('Arial', 16)

        self.human_color = human_color
        self.board = Board()
        self.selected_sq: Optional[Tuple[int,int]] = None
        self.selected_hand: Optional[int] = None  # PieceType index
        self.legal_moves: List[Move] = generate_legal_moves(self.board)
        self.highlighted: List[Tuple[int,int]] = []
        self.status_msg = '先手（あなた）の番です'
        self.game_over = False
        self.ai_thinking = False
        self.promotion_pending: Optional[Tuple[Move, Move]] = None  # (no-promo move, promo move)
        self.move_history: List[str] = []
        self._check_cache = None   # {BLACK: bool, WHITE: bool}, invalidated on each board change
        self._ai_callback = None

    def _invalidate_check_cache(self):
        self._check_cache = None

    def _get_check_cache(self):
        if self._check_cache is None:
            self._check_cache = {
                BLACK: self.board.is_in_check(BLACK),
                WHITE: self.board.is_in_check(WHITE),
            }
        return self._check_cache

    def _launch_ai_thread(self):
        board_snapshot = self.board  # immutable — safe to capture
        def _think():
            move = self._ai_callback(board_snapshot)
            pygame.event.post(pygame.event.Event(AI_MOVE_EVENT, {'move': move}))
        threading.Thread(target=_think, daemon=True).start()

    def _board_origin(self) -> Tuple[int, int]:
        return (PANEL, TOP)

    def _sq_to_pixel(self, row: int, col: int) -> Tuple[int, int]:
        ox, oy = self._board_origin()
        return (ox + col * CELL, oy + row * CELL)

    def _pixel_to_sq(self, px: int, py: int) -> Optional[Tuple[int, int]]:
        ox, oy = self._board_origin()
        c = (px - ox) // CELL
        r = (py - oy) // CELL
        if 0 <= r < 9 and 0 <= c < 9:
            return (r, c)
        return None

    def _draw_board(self):
        ox, oy = self._board_origin()
        self.screen.fill(BG_COLOR, (ox, oy, BOARD_W, BOARD_H))

        # Grid lines
        for i in range(10):
            pygame.draw.line(self.screen, GRID_COLOR, (ox, oy + i*CELL), (ox + BOARD_W, oy + i*CELL), 2)
            pygame.draw.line(self.screen, GRID_COLOR, (ox + i*CELL, oy), (ox + i*CELL, oy + BOARD_H), 2)

        # Highlighted squares
        for (r, c) in self.highlighted:
            x, y = self._sq_to_pixel(r, c)
            s = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
            s.fill((100, 200, 100, 80))
            self.screen.blit(s, (x, y))
            pygame.draw.circle(self.screen, LEGAL_DOT, (x + CELL//2, y + CELL//2), 8)

        # Selected square
        if self.selected_sq:
            r, c = self.selected_sq
            x, y = self._sq_to_pixel(r, c)
            pygame.draw.rect(self.screen, SELECT_COLOR, (x+1, y+1, CELL-2, CELL-2), 3)

        # King in check (cached per board state — recomputed only when board changes)
        in_check = self._get_check_cache()
        for color in (BLACK, WHITE):
            if in_check[color]:
                ksq = self.board.king_sq(color)
                if ksq:
                    x, y = self._sq_to_pixel(*ksq)
                    pygame.draw.rect(self.screen, CHECK_COLOR, (x+1, y+1, CELL-2, CELL-2), 3)

        # Pieces
        for r in range(9):
            for c in range(9):
                p = self.board.piece_at(r, c)
                if p == Piece.EMPTY:
                    continue
                x, y = self._sq_to_pixel(r, c)
                cx, cy = x + CELL//2, y + CELL//2
                color = piece_color(p)
                kanji = PIECE_KANJI.get(p, '?')
                prom = is_promoted(p)

                # Draw piece body
                pts = self._piece_polygon(cx, cy, color)
                fg = BLACK_PIECE if color == BLACK else WHITE_PIECE
                pygame.draw.polygon(self.screen, fg, pts)
                pygame.draw.polygon(self.screen, GRID_COLOR, pts, 2)

                # Kanji
                txt_color = WHITE_PIECE if color == BLACK else BLACK_PIECE
                if prom:
                    txt_color = (200, 50, 50) if color == BLACK else (200, 50, 50)
                surf = self.font_md.render(kanji, True, txt_color)
                rect = surf.get_rect(center=(cx, cy))
                if color == WHITE:
                    surf = pygame.transform.rotate(surf, 180)
                self.screen.blit(surf, rect)

    def _piece_polygon(self, cx, cy, color):
        half = CELL // 2 - 4
        tip = 10
        if color == BLACK:
            return [(cx, cy - half), (cx - half + tip, cy + half),
                    (cx + half - tip, cy + half)]
        else:
            return [(cx, cy + half), (cx - half + tip, cy - half),
                    (cx + half - tip, cy - half)]

    def _draw_panel(self, color: int):
        """Draw hand pieces panel for one player."""
        is_left = (color == WHITE)
        ox = 0 if is_left else (PANEL + BOARD_W)
        oy = TOP

        # Panel background
        self.screen.fill(PANEL_BG, (ox, oy, PANEL, BOARD_H))
        label = '後手（AI）の持ち駒' if color == WHITE else '先手（あなた）の持ち駒'
        if color == self.human_color:
            label = '先手（あなた）の持ち駒' if color == BLACK else '後手（あなた）の持ち駒'
        surf = self.font_sm.render(label, True, GRID_COLOR)
        self.screen.blit(surf, (ox + 5, oy + 5))

        for pt in range(NUM_PIECE_TYPES):
            count = self.board.hand[color][pt]
            if count == 0:
                continue
            row = pt
            y = oy + 30 + row * 32
            kanji = HAND_LABELS[pt]
            fg = BLACK_PIECE if color == BLACK else WHITE_PIECE
            bg = (240, 220, 180) if self.selected_hand == pt and self.board.side_to_move == color == self.human_color else PANEL_BG
            pygame.draw.rect(self.screen, bg, (ox + 10, y, 110, 28), border_radius=4)
            pygame.draw.rect(self.screen, GRID_COLOR, (ox + 10, y, 110, 28), 1, border_radius=4)
            piece_surf = self.font_md.render(f'{kanji} ×{count}', True, fg if fg != WHITE_PIECE else GRID_COLOR)
            self.screen.blit(piece_surf, (ox + 16, y + 3))

    def _draw_status(self):
        pygame.draw.rect(self.screen, STATUS_BG, (0, 0, WIN_W, TOP))
        surf = self.font_md.render(self.status_msg, True, STATUS_FG)
        self.screen.blit(surf, (10, 15))
        # Move counter
        mc = self.font_sm.render(f'手数: {self.board.move_count}', True, (180, 180, 180))
        self.screen.blit(mc, (WIN_W - 120, 20))

    def _draw_promotion_dialog(self):
        """Ask user whether to promote."""
        overlay = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 140))
        self.screen.blit(overlay, (0, 0))

        dw, dh = 320, 160
        dx = (WIN_W - dw) // 2
        dy = (WIN_H - dh) // 2
        pygame.draw.rect(self.screen, (240, 220, 180), (dx, dy, dw, dh), border_radius=10)
        pygame.draw.rect(self.screen, GRID_COLOR, (dx, dy, dw, dh), 2, border_radius=10)

        q = self.font_md.render('成りますか？', True, GRID_COLOR)
        self.screen.blit(q, (dx + dw//2 - q.get_width()//2, dy + 20))

        # Yes button
        pygame.draw.rect(self.screen, BUTTON_COLOR, (dx+30, dy+80, 100, 44), border_radius=6)
        y_txt = self.font_md.render('成る', True, BUTTON_TEXT)
        self.screen.blit(y_txt, (dx+30 + 50 - y_txt.get_width()//2, dy+92))

        # No button
        pygame.draw.rect(self.screen, (160,100,80), (dx+190, dy+80, 100, 44), border_radius=6)
        n_txt = self.font_md.render('成らない', True, BUTTON_TEXT)
        self.screen.blit(n_txt, (dx+190 + 50 - n_txt.get_width()//2, dy+92))

        return (dx+30, dy+80, 100, 44), (dx+190, dy+80, 100, 44)

    def _handle_board_click(self, sq: Tuple[int,int]):
        r, c = sq
        p = self.board.piece_at(r, c)

        # Drop mode
        if self.selected_hand is not None:
            drop_move = Move(None, (r, c), drop_piece=self.selected_hand)
            if drop_move in self.legal_moves:
                self._apply_human_move(drop_move)
            self.selected_hand = None
            self.highlighted = []
            return

        # Piece selected -> destination click
        if self.selected_sq is not None:
            # Check if this is a legal destination
            candidate = [mv for mv in self.legal_moves
                         if mv.from_sq == self.selected_sq and mv.to_sq == (r, c)]
            if candidate:
                promo_variants = [mv for mv in candidate if mv.promotion]
                no_promo_variants = [mv for mv in candidate if not mv.promotion]
                if promo_variants and no_promo_variants:
                    self.promotion_pending = (no_promo_variants[0], promo_variants[0])
                elif promo_variants:
                    self._apply_human_move(promo_variants[0])
                else:
                    self._apply_human_move(no_promo_variants[0])
                self.selected_sq = None
                self.highlighted = []
                return

            # Re-select own piece
            if p != Piece.EMPTY and piece_color(p) == self.human_color:
                self.selected_sq = sq
                self._update_highlights()
                return

            self.selected_sq = None
            self.highlighted = []
            return

        # Select own piece
        if p != Piece.EMPTY and piece_color(p) == self.human_color:
            self.selected_sq = sq
            self._update_highlights()

    def _handle_hand_click(self, px: int, py: int, color: int):
        if color != self.human_color or self.board.side_to_move != self.human_color:
            return
        is_left = (color == WHITE)
        ox = 0 if is_left else (PANEL + BOARD_W)
        oy = TOP
        for pt in range(NUM_PIECE_TYPES):
            if self.board.hand[color][pt] == 0:
                continue
            row = pt
            y = oy + 30 + row * 32
            if ox+10 <= px <= ox+120 and y <= py <= y+28:
                self.selected_hand = pt
                self.selected_sq = None
                # Highlight drop squares
                self.highlighted = []
                for mv in self.legal_moves:
                    if mv.is_drop() and mv.drop_piece == pt:
                        self.highlighted.append(mv.to_sq)
                return

    def _update_highlights(self):
        self.highlighted = []
        if self.selected_sq is None:
            return
        for mv in self.legal_moves:
            if mv.from_sq == self.selected_sq:
                self.highlighted.append(mv.to_sq)

    def _apply_human_move(self, move: Move):
        self.board = self.board.apply_move(move)
        self.move_history.append(str(move))
        self.legal_moves = generate_legal_moves(self.board)
        self._invalidate_check_cache()
        self._check_game_over()
        if not self.game_over:
            self.status_msg = 'AIが考えています...'
            self.ai_thinking = True
            self._launch_ai_thread()

    def _apply_ai_move(self, move: Move):
        self.board = self.board.apply_move(move)
        self.move_history.append(str(move))
        self.legal_moves = generate_legal_moves(self.board)
        self._invalidate_check_cache()
        self._check_game_over()
        if not self.game_over:
            if self.board.side_to_move == self.human_color:
                self.status_msg = 'あなたの番です'
            else:
                self.status_msg = 'AIが考えています...'

    def _check_game_over(self):
        done, winner = self.board.is_game_over()
        if done:
            self.game_over = True
            self.ai_thinking = False
            if winner is None:
                self.status_msg = '引き分けです'
            elif winner == self.human_color:
                self.status_msg = 'あなたの勝ちです！おめでとうございます！'
            else:
                self.status_msg = 'AIの勝ちです。次は勝てるかも！'

    def run(self, ai_callback):
        """
        ai_callback: callable(board) -> Move
        Called when it's the AI's turn. Runs in a background thread.
        """
        self._ai_callback = ai_callback
        running = True
        promo_rects = None

        while running:
            self.clock.tick(30)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == AI_MOVE_EVENT:
                    self.ai_thinking = False
                    if not self.game_over:
                        move = event.move
                        if move:
                            self._apply_ai_move(move)
                        else:
                            self.status_msg = 'AIが投了しました。あなたの勝ちです！'
                            self.game_over = True

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    px, py = event.pos

                    if self.game_over:
                        continue

                    # Promotion dialog
                    if self.promotion_pending:
                        if promo_rects:
                            yes_r, no_r = promo_rects
                            if yes_r[0] <= px <= yes_r[0]+yes_r[2] and yes_r[1] <= py <= yes_r[1]+yes_r[3]:
                                self._apply_human_move(self.promotion_pending[1])
                                self.promotion_pending = None
                            elif no_r[0] <= px <= no_r[0]+no_r[2] and no_r[1] <= py <= no_r[1]+no_r[3]:
                                self._apply_human_move(self.promotion_pending[0])
                                self.promotion_pending = None
                        continue

                    if self.board.side_to_move != self.human_color:
                        continue

                    sq = self._pixel_to_sq(px, py)
                    if sq:
                        self._handle_board_click(sq)
                    else:
                        # Hand panel click
                        if px < PANEL:
                            self._handle_hand_click(px, py, WHITE)
                        elif px > PANEL + BOARD_W:
                            self._handle_hand_click(px, py, BLACK)

            # Draw
            self.screen.fill((30, 30, 30))
            self._draw_status()
            self._draw_board()
            self._draw_panel(BLACK)
            self._draw_panel(WHITE)

            if self.promotion_pending:
                promo_rects = self._draw_promotion_dialog()

            pygame.display.flip()

        pygame.quit()
