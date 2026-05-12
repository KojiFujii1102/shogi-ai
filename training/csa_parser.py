"""CSA format kifu parser.

CSA形式の棋譜ファイルを読み込み、(state_tensor, policy, value) のリストに変換する。

座標変換:
  CSA 筋 f (1-9) → board col = 9 - f  (筋1=col8, 筋9=col0)
  CSA 段 r (1-9) → board row = r - 1   (1段=row0, 9段=row8)
"""

import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple

from ..shogi.board import Board, Move
from ..shogi.pieces import (
    Piece, PieceType, BLACK, WHITE, NUM_PIECE_TYPES,
    make_piece, is_promoted,
)
from ..network.encoder import board_to_tensor, move_to_action, _ACTION_SIZE_ACTUAL


# CSA駒名 → (PieceType, 成り駒か)
_CSA_PIECE_TYPE: dict = {
    'FU': PieceType.PAWN,
    'KY': PieceType.LANCE,
    'KE': PieceType.KNIGHT,
    'GI': PieceType.SILVER,
    'KI': PieceType.GOLD,
    'KA': PieceType.BISHOP,
    'HI': PieceType.ROOK,
    'OU': PieceType.KING,
    'TO': PieceType.PAWN,
    'NY': PieceType.LANCE,
    'NK': PieceType.KNIGHT,
    'NG': PieceType.SILVER,
    'UM': PieceType.BISHOP,
    'RY': PieceType.ROOK,
}

_CSA_IS_PROMOTED = frozenset({'TO', 'NY', 'NK', 'NG', 'UM', 'RY'})


def _csa_sq(file_ch: str, rank_ch: str) -> Tuple[int, int]:
    return (int(rank_ch) - 1, 9 - int(file_ch))


def _parse_move(line: str, board: Board) -> Optional[Move]:
    """'+7776FU' → Move。解析不能なら None。"""
    if len(line) < 7:
        return None
    pname = line[5:7]
    if pname not in _CSA_PIECE_TYPE:
        return None

    dest_pt = _CSA_PIECE_TYPE[pname]
    dest_promoted = pname in _CSA_IS_PROMOTED
    to_row, to_col = _csa_sq(line[3], line[4])

    # 打ち駒
    if line[1] == '0' and line[2] == '0':
        return Move(from_sq=None, to_sq=(to_row, to_col),
                    promotion=False, drop_piece=dest_pt)

    from_row, from_col = _csa_sq(line[1], line[2])
    src_promoted = is_promoted(board.piece_at(from_row, from_col))
    promotion = dest_promoted and not src_promoted

    return Move(from_sq=(from_row, from_col), to_sq=(to_row, to_col),
                promotion=promotion, drop_piece=None)


def _build_board_from_p_lines(p_lines: List[str]) -> Board:
    """P1-P9 / P+/P- / PI 行から Board を構築する。"""
    board = Board.__new__(Board)
    board.squares = np.zeros((9, 9), dtype=np.int8)
    board.hand = [[0] * NUM_PIECE_TYPES, [0] * NUM_PIECE_TYPES]
    board.side_to_move = BLACK
    board.move_count = 1
    board._history = []

    for line in p_lines:
        # PI: 平手初期配置
        if line.startswith('PI'):
            board.squares = Board().squares.copy()
            board.hand = [[0] * NUM_PIECE_TYPES, [0] * NUM_PIECE_TYPES]

        # P1-P9: 盤面一行ずつ
        elif len(line) >= 2 and line[0] == 'P' and line[1].isdigit():
            rank = int(line[1]) - 1
            sq_str = line[2:]
            for col in range(9):
                chunk = sq_str[col * 3: col * 3 + 3] if col * 3 + 3 <= len(sq_str) else '   '
                if not chunk or chunk[0] not in ('+', '-'):
                    board.squares[rank][col] = Piece.EMPTY
                else:
                    color = BLACK if chunk[0] == '+' else WHITE
                    pname = chunk[1:3]
                    if pname not in _CSA_PIECE_TYPE:
                        continue
                    pt = _CSA_PIECE_TYPE[pname]
                    promo = pname in _CSA_IS_PROMOTED
                    if pt == PieceType.KING:
                        piece = Piece.B_KING if color == BLACK else Piece.W_KING
                    else:
                        piece = make_piece(color, pt, promo)
                    board.squares[rank][col] = piece

        # P+/P-: 持ち駒
        elif len(line) >= 2 and line[0] == 'P' and line[1] in ('+', '-'):
            color = BLACK if line[1] == '+' else WHITE
            rest = line[2:]
            i = 0
            while i + 4 <= len(rest):
                sq = rest[i:i+2]
                pname = rest[i+2:i+4]
                i += 4
                if sq == '00' and pname in _CSA_PIECE_TYPE:
                    pt = _CSA_PIECE_TYPE[pname]
                    if pt < NUM_PIECE_TYPES:
                        board.hand[color][pt] += 1

    key = board._position_key()
    board._position_counts = {key: 1}
    return board


def parse_csa_game(lines: List[str]) -> Optional[List[Tuple]]:
    """
    CSA1ゲーム分の行リストを解析し [(state_np, policy_sparse, value), ...] を返す。
    解析に失敗した場合は None。
    """
    p_lines: List[str] = []
    move_strs: List[str] = []
    result_line: Optional[str] = None

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        c0 = line[0]

        if c0 in ("'", '$', 'N', 'V'):
            continue
        if c0 == 'T':
            continue  # 消費時間
        if c0 == 'P':
            p_lines.append(line)
            continue
        if line in ('+', '-'):
            continue  # 手番宣言
        if c0 == '%':
            result_line = line
            break
        if c0 in ('+', '-') and len(line) >= 7:
            move_strs.append(line)

    if not move_strs:
        return None

    board = _build_board_from_p_lines(p_lines) if p_lines else Board()

    history: List[Tuple] = []

    for mv_str in move_strs:
        try:
            move = _parse_move(mv_str, board)
            if move is None:
                return None

            state_np = board_to_tensor(board, device='cpu').numpy()
            action_idx = move_to_action(move, board)

            if 0 <= action_idx < _ACTION_SIZE_ACTUAL:
                history.append((state_np, action_idx, board.side_to_move))

            board = board.apply_move(move)
        except Exception:
            return None

    if not history:
        return None

    # 勝敗判定
    winner = None
    if result_line == '%TORYO':
        winner = 1 - board.side_to_move   # 投了した側の相手が勝ち
    elif result_line == '%KACHI':
        winner = board.side_to_move       # 入玉宣言

    # 学習データ構築
    result = []
    for state_np, action_idx, side in history:
        if winner is None:
            value = 0.0
        elif winner == side:
            value = 1.0
        else:
            value = -1.0

        policy = (np.array([action_idx], dtype=np.int16),
                  np.array([1.0], dtype=np.float16))
        result.append((state_np, policy, float(value)))

    return result


def load_csa_file(path: Path) -> List[List[Tuple]]:
    """1つの CSA ファイル（複数ゲーム含む可能性あり）を読み込む。"""
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            content = f.read()
    except Exception:
        return []

    results = []
    for block in content.split('/'):
        lines = block.splitlines()
        # 指し手行が含まれていないブロックはスキップ
        if not any(
            (l.strip().startswith('+') or l.strip().startswith('-'))
            and len(l.strip()) >= 7
            for l in lines
        ):
            continue
        game_data = parse_csa_game(lines)
        if game_data:
            results.append(game_data)

    return results


def load_csa_directory(directory: str, max_games: int = 0,
                       verbose: bool = True) -> List[Tuple]:
    """
    ディレクトリ以下の全 .csa ファイルを再帰的に読み込む。

    Args:
        directory: CSAファイルが入ったディレクトリ
        max_games: 読み込む最大ゲーム数 (0=制限なし)
        verbose:   進捗を表示するか

    Returns:
        (state_np, policy_sparse, value) のフラットなリスト
    """
    dir_path = Path(directory)
    csa_files = sorted(dir_path.glob('**/*.csa'))

    if verbose:
        print(f"CSAファイル: {len(csa_files)}件 ({directory})", flush=True)

    all_data: List[Tuple] = []
    game_count = 0

    for i, path in enumerate(csa_files):
        if max_games > 0 and game_count >= max_games:
            break

        for game_data in load_csa_file(path):
            if max_games > 0 and game_count >= max_games:
                break
            all_data.extend(game_data)
            game_count += 1

        if verbose and (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(csa_files)} files | "
                  f"{game_count} games | {len(all_data)} positions", flush=True)

    if verbose:
        print(f"読み込み完了: {game_count}ゲーム, {len(all_data)}局面", flush=True)

    return all_data
