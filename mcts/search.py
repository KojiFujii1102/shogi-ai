"""AlphaZero MCTS search."""
import numpy as np
import torch
from typing import Optional, Tuple, List
from .node import MCTSNode
from ..shogi.board import Board, Move
from ..shogi.move_gen import generate_legal_moves
from ..network.encoder import board_to_tensor, move_to_action, action_to_move, moves_to_policy_mask
from ..network.model import ShogiNet

DIRICHLET_ALPHA = 0.3
DIRICHLET_EPSILON = 0.25


class MCTS:
    def __init__(self, model: ShogiNet, num_simulations: int = 400, device: str = 'cpu'):
        self.model = model
        self.num_simulations = num_simulations
        self.device = device

    def _evaluate(self, board: Board) -> Tuple[np.ndarray, float]:
        """Run neural network on board, return (policy, value)."""
        tensor = board_to_tensor(board, device=self.device)
        policy, value = self.model.predict(tensor)
        return policy, value

    def _run_simulation(self, root: MCTSNode, board: Board):
        node = root
        search_board = board.copy()
        path = [node]

        # Selection
        while node.is_expanded and node.children:
            node = node.select_child()
            path.append(node)
            mv_action = node.move
            legal = generate_legal_moves(search_board)
            mv = action_to_move(mv_action, search_board, legal)
            if mv is None:
                break
            search_board = search_board.apply_move(mv)

        # Check terminal
        done, winner = search_board.is_game_over()
        if done:
            if winner is None:
                value = 0.0
            else:
                value = 1.0 if winner == board.side_to_move else -1.0
        else:
            # Expansion
            policy, value = self._evaluate(search_board)
            legal = generate_legal_moves(search_board)
            if legal:
                mask = moves_to_policy_mask(legal, search_board)
                masked_policy = policy[:len(mask)] * mask
                s = masked_policy.sum()
                if s > 0:
                    masked_policy /= s
                else:
                    masked_policy = mask / mask.sum()

                actions = [move_to_action(mv, search_board) for mv in legal]
                node.expand(actions, masked_policy)

        # Backup
        node.backup(value)

    def get_action_probs(self, board: Board, temperature: float = 1.0,
                         add_dirichlet: bool = False) -> Tuple[List[Move], np.ndarray]:
        """Run MCTS and return (legal_moves, probabilities)."""
        legal = generate_legal_moves(board)
        if not legal:
            return [], np.array([])

        # Initialize root
        policy, _ = self._evaluate(board)
        mask = moves_to_policy_mask(legal, board)
        masked = policy[:len(mask)] * mask
        s = masked.sum()
        if s > 0:
            masked /= s
        else:
            masked = mask / mask.sum()

        root = MCTSNode(prior=1.0)
        actions = [move_to_action(mv, board) for mv in legal]
        root.expand(actions, masked)
        root.visit_count = 1

        if add_dirichlet:
            noise = np.random.dirichlet([DIRICHLET_ALPHA] * len(root.children))
            for (action, child), n in zip(root.children.items(), noise):
                child.prior = (1 - DIRICHLET_EPSILON) * child.prior + DIRICHLET_EPSILON * n

        for _ in range(self.num_simulations):
            self._run_simulation(root, board)

        # Build move probability vector
        visit_counts = np.array([
            root.children.get(move_to_action(mv, board), MCTSNode(0)).visit_count
            for mv in legal
        ], dtype=np.float32)

        if temperature == 0:
            probs = np.zeros(len(legal), dtype=np.float32)
            probs[np.argmax(visit_counts)] = 1.0
        else:
            visit_counts = visit_counts ** (1.0 / temperature)
            probs = visit_counts / visit_counts.sum()

        return legal, probs

    def select_move(self, board: Board, temperature: float = 1.0,
                    add_dirichlet: bool = False) -> Optional[Move]:
        legal, probs = self.get_action_probs(board, temperature, add_dirichlet)
        if not legal:
            return None
        idx = np.random.choice(len(legal), p=probs)
        return legal[idx]
