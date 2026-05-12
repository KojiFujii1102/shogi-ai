"""Self-play game generation."""
import gc
import os
import time
import numpy as np
from typing import List, Tuple

try:
    import psutil
    _PROCESS = psutil.Process(os.getpid())
    def _ram_mb() -> float:
        return _PROCESS.memory_info().rss / 1024 / 1024
except ImportError:
    def _ram_mb() -> float:
        return 0.0
from ..shogi.board import Board
from ..shogi.move_gen import generate_legal_moves
from ..network.model import ShogiNet
from ..network.encoder import board_to_tensor, moves_to_policy_mask, move_to_action, _ACTION_SIZE_ACTUAL
from ..mcts.search import MCTS

EPSILON_RANDOM = 0.10  # temperature フェーズ後に 10% の確率でランダム手を選ぶ


def play_one_game(model: ShogiNet, num_simulations: int = 400,
                  device: str = 'cpu', temperature_moves: int = 30,
                  verbose: bool = False,
                  use_material_eval: bool = False) -> Tuple[List[Tuple], str]:
    """
    Play one self-play game.
    Returns list of (state_np, policy_np, outcome) where outcome ∈ {-1, 0, 1}
    relative to the player whose turn it was.
    """
    board = Board()
    mcts = MCTS(model, num_simulations=num_simulations, device=device)
    history = []  # (state_np, policy_np, side_to_move)

    while True:
        done, winner = board.is_game_over()
        if done:
            break

        temp = 1.0 if board.move_count <= temperature_moves else 0.0
        legal, probs = mcts.get_action_probs(board, temperature=temp, add_dirichlet=True,
                                              game_pos_counts=board._position_counts)
        if not legal:
            break

        # 千日手強制回避: 3回出現済みの局面に移動する手を確率0にする
        if board._position_counts:
            rep_counts = np.array([
                board._position_counts.get(
                    board.apply_move(mv, track_repetitions=False)._position_key(), 0
                )
                for mv in legal
            ])
            mask = rep_counts < 3
            if mask.any():
                probs = probs * mask
                if probs.sum() > 0:
                    probs = probs / probs.sum()
            else:
                # 全手がブロック対象 — 最も繰り返しの少ない局面を優先
                min_rep = int(rep_counts.min())
                escape = (rep_counts == min_rep).astype(np.float32)
                probs = probs * escape
                if probs.sum() > 0:
                    probs = probs / probs.sum()

        # Store sparse policy: only legal move indices + probabilities
        # (60 legal moves × 4 bytes) vs (13689 × 2 bytes dense) → ~99% reduction
        state_tensor = board_to_tensor(board, device='cpu').numpy()
        idx_list, prob_list = [], []
        for mv, prob in zip(legal, probs):
            idx = move_to_action(mv, board)
            if 0 <= idx < _ACTION_SIZE_ACTUAL:
                idx_list.append(idx)
                prob_list.append(prob)
        policy = (np.array(idx_list, dtype=np.int16),
                  np.array(prob_list, dtype=np.float16))

        history.append((state_tensor, policy, board.side_to_move))

        # 手の選択:
        #   temperature フェーズ → 訪問数に比例してサンプリング
        #   それ以降 → 10% の確率でランダム手（探索）、90% で最善手
        if temp > 0:
            idx = np.random.choice(len(legal), p=probs)
        elif np.random.random() < EPSILON_RANDOM:
            raw_idx = np.random.randint(len(legal))
            if mask.any() and not mask[raw_idx]:
                print(f"    [千日手回避] ランダム選択が千日手手を指定"
                      f" (全{len(legal)}手, 安全{int(mask.sum())}手) → 安全な手に変更", flush=True)
                safe_indices = np.where(mask)[0]
                idx = int(np.random.choice(safe_indices))
            else:
                idx = raw_idx
        else:
            idx = int(np.argmax(probs))
        move = legal[idx]
        board = board.apply_move(move)

        if board.move_count % 50 == 0:
            try:
                import torch
                gpu_info = f"  GPU: {torch.cuda.memory_allocated()/1024/1024:.0f}/{torch.cuda.memory_reserved()/1024/1024:.0f} MB" if torch.cuda.is_available() else ""
            except Exception:
                gpu_info = ""
            print(f"    [move {board.move_count}]{gpu_info}", flush=True)

        if verbose:
            print(f"Move {board.move_count}: {move}")

    # Determine outcome
    _, winner = board.is_game_over()

    # If draw, optionally decide winner by material advantage
    material_used = False
    if winner is None and use_material_eval:
        winner = board.material_winner()
        if winner is not None:
            material_used = True

    # Assign values
    result = []
    for state_np, policy_np, side in history:
        if winner is None:
            value = -0.2
        elif winner == side:
            value = 1.0
        else:
            value = -1.0
        result.append((state_np, policy_np, value))

    if winner is None:
        result_str = f"draw({board.move_count}moves)"
    elif material_used:
        result_str = f"{'Black' if winner == 0 else 'White'} leads[material]({board.move_count}moves)"
    else:
        result_str = f"{'Black' if winner == 0 else 'White'} wins({board.move_count}moves)"

    if verbose:
        print(f"Game over after {board.move_count} moves. {result_str}")

    return result, result_str


def _gpu_mb() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / 1024 / 1024
            reserv = torch.cuda.memory_reserved() / 1024 / 1024
            return f"GPU: {alloc:.0f}/{reserv:.0f} MB"
    except Exception:
        pass
    return ""


def _flush_gpu(device: str = 'cuda'):
    gc.collect()
    if device == 'cpu':
        return
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_self_play(model: ShogiNet, num_games: int, num_simulations: int = 400,
                  device: str = 'cpu', use_material_eval: bool = False) -> List[Tuple]:
    """Run multiple self-play games and return all training data."""
    all_data = []
    ram_start = _ram_mb()
    print(f"  [自己対局開始] {num_games}ゲーム", flush=True)
    for i in range(num_games):
        _flush_gpu(device)
        print(f"Self-play game {i+1}/{num_games}...  {_gpu_mb()}", flush=True)
        ram_before = _ram_mb()
        t0 = time.time()
        try:
            game_data, result_str = play_one_game(model, num_simulations=num_simulations,
                                                   device=device, use_material_eval=use_material_eval)
        except RuntimeError as e:
            # Catch CUDA OOM and other PyTorch runtime errors
            print(f"  Game {i+1} RuntimeError: {e} — skipping", flush=True)
            _flush_gpu()
            continue
        except Exception as e:
            print(f"  Game {i+1} error: {e} — skipping", flush=True)
            _flush_gpu(device)
            continue
        elapsed = time.time() - t0
        all_data.extend(game_data)
        _flush_gpu(device)
        ram_after = _ram_mb()
        delta = ram_after - ram_before
        sign = '+' if delta >= 0 else ''
        print(f"  -> {len(game_data)} positions collected ({elapsed:.1f}s) [{result_str}] "
              f"RAM: {ram_after:.0f} MB ({sign}{delta:.0f} MB)  {_gpu_mb()}", flush=True)
    print(f"  [自己対局終了] RAM増加: {_ram_mb() - ram_start:+.0f} MB", flush=True)
    return all_data
