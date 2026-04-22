"""Self-play game generation."""
import numpy as np
from typing import List, Tuple
from ..shogi.board import Board
from ..shogi.move_gen import generate_legal_moves
from ..network.model import ShogiNet
from ..network.encoder import board_to_tensor, moves_to_policy_mask, move_to_action, _ACTION_SIZE_ACTUAL
from ..mcts.search import MCTS


def play_one_game(model: ShogiNet, num_simulations: int = 400,
                  device: str = 'cpu', temperature_moves: int = 15,
                  verbose: bool = False) -> List[Tuple]:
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
        legal, probs = mcts.get_action_probs(board, temperature=temp, add_dirichlet=True)
        if not legal:
            break

        # Store (state, policy_over_all_actions, side)
        state_tensor = board_to_tensor(board, device='cpu').numpy()
        policy = np.zeros(_ACTION_SIZE_ACTUAL, dtype=np.float32)
        for mv, prob in zip(legal, probs):
            idx = move_to_action(mv, board)
            if 0 <= idx < _ACTION_SIZE_ACTUAL:
                policy[idx] = prob

        history.append((state_tensor, policy, board.side_to_move))

        # Sample move
        idx = np.random.choice(len(legal), p=probs)
        move = legal[idx]
        board = board.apply_move(move)

        if verbose:
            print(f"Move {board.move_count}: {move}")

    # Determine outcome
    _, winner = board.is_game_over()

    # Assign values
    result = []
    for state_np, policy_np, side in history:
        if winner is None:
            value = 0.0
        elif winner == side:
            value = 1.0
        else:
            value = -1.0
        result.append((state_np, policy_np, value))

    if verbose:
        outcome_str = f"Winner: {'Black' if winner == 0 else 'White' if winner == 1 else 'Draw'}"
        print(f"Game over after {board.move_count} moves. {outcome_str}")

    return result


def run_self_play(model: ShogiNet, num_games: int, num_simulations: int = 400,
                  device: str = 'cpu') -> List[Tuple]:
    """Run multiple self-play games and return all training data."""
    all_data = []
    for i in range(num_games):
        print(f"Self-play game {i+1}/{num_games}...")
        game_data = play_one_game(model, num_simulations=num_simulations, device=device)
        all_data.extend(game_data)
        print(f"  -> {len(game_data)} positions collected")
    return all_data
