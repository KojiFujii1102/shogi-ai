"""AlphaZero MCTS search."""
import numpy as np
from typing import Optional, Tuple, List
from .node import MCTSNode
from ..shogi.board import Board, Move
from ..shogi.move_gen import generate_legal_moves
from ..network.encoder import board_to_tensor, move_to_action, moves_to_policy_mask
from ..network.model import ShogiNet

DIRICHLET_ALPHA = 0.3
DIRICHLET_EPSILON = 0.25


REPETITION_THRESHOLD = 3   # ゲームでこの回数以上登場した局面はペナルティ
REPETITION_PENALTY   = -1.0  # 千日手接近ペナルティ値
DRAW_PENALTY         = -0.3  # シミュレーション内の千日手/手数切れペナルティ値


class MCTS:
    def __init__(self, model: ShogiNet, num_simulations: int = 400, device: str = 'cpu'):
        self.model = model
        self.num_simulations = num_simulations
        self.device = device
        self._game_pos_counts: dict = {}  # ゲームの局面履歴（千日手回避用）

    def _evaluate(self, board: Board) -> Tuple[np.ndarray, float]:
        """Run neural network on board, return (policy, value)."""
        tensor = board_to_tensor(board, device=self.device)
        policy, value = self.model.predict(tensor)
        return policy, value

    def _run_simulation(self, root: MCTSNode, board: Board):
        node = root
        search_board = board  # apply_move is immutable — no copy needed
        path = [node]

        # Selection: use cached board_move on each node to avoid re-generating legal moves
        while node.is_expanded and node.children:
            node = node.select_child()
            path.append(node)
            if node.board_move is None:
                break
            search_board = search_board.apply_move(node.board_move, track_repetitions=False)

            # 千日手接近チェック: ゲーム履歴で既に3回登場した局面への移動を嫌う
            if self._game_pos_counts:
                key = search_board._position_key()
                if self._game_pos_counts.get(key, 0) >= REPETITION_THRESHOLD:
                    MCTSNode.backup_path(path, REPETITION_PENALTY)
                    return

        # Check terminal
        done, winner = search_board.is_game_over()
        if done:
            if winner is None:
                value = DRAW_PENALTY  # 千日手/手数切れも不利扱い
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
                node.expand(actions, masked_policy, legal)

        # Backup along recorded path (no parent references needed)
        MCTSNode.backup_path(path, value)

    def get_action_probs(self, board: Board, temperature: float = 1.0,
                         add_dirichlet: bool = False,
                         game_pos_counts: dict = None) -> Tuple[List[Move], np.ndarray]:
        """Run MCTS and return (legal_moves, probabilities)."""
        self._game_pos_counts = game_pos_counts or {}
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
        root.expand(actions, masked, legal)
        root.visit_count = 1

        if add_dirichlet:
            noise = np.random.dirichlet([DIRICHLET_ALPHA] * len(root.children))
            for (action, child), n in zip(root.children.items(), noise):
                child.prior = (1 - DIRICHLET_EPSILON) * child.prior + DIRICHLET_EPSILON * n

        for _ in range(self.num_simulations):
            self._run_simulation(root, board)

        # Build move probability vector
        action_visits = {a: n.visit_count for a, n in root.children.items()}
        visit_counts = np.array([
            action_visits.get(move_to_action(mv, board), 0)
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
