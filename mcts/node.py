"""MCTS Node for AlphaZero-style search."""
import math
import numpy as np
from typing import Dict, List

C_PUCT = 1.5  # exploration constant


class MCTSNode:
    __slots__ = ['move', 'board_move', 'children', 'prior', 'visit_count', 'value_sum', 'is_expanded']

    def __init__(self, prior: float, move=None):
        self.move = move          # action index that led to this node
        self.board_move = None    # Move object for direct board.apply_move()
        self.children: Dict[int, 'MCTSNode'] = {}
        self.prior = prior
        self.visit_count = 0
        self.value_sum = 0.0
        self.is_expanded = False

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def ucb_score(self, parent_visit_count: int) -> float:
        """PUCT score."""
        u = C_PUCT * self.prior * math.sqrt(parent_visit_count) / (1 + self.visit_count)
        return self.q_value + u

    def select_child(self) -> 'MCTSNode':
        """Select child with highest UCB score."""
        best_score = -float('inf')
        best_child = None
        n = self.visit_count
        for child in self.children.values():
            score = child.ucb_score(n)
            if score != score:  # NaN guard
                score = 0.0
            if score > best_score:
                best_score = score
                best_child = child
        if best_child is None:
            best_child = next(iter(self.children.values()))
        return best_child

    def expand(self, actions: List[int], priors: np.ndarray, legal_moves=None):
        """Create child nodes from policy network output."""
        self.is_expanded = True
        for i, action in enumerate(actions):
            if action not in self.children:
                child = MCTSNode(prior=float(priors[action]), move=action)
                if legal_moves is not None:
                    child.board_move = legal_moves[i]
                self.children[action] = child

    @staticmethod
    def backup_path(path: List['MCTSNode'], value: float):
        """Propagate value along path (negamax style). No parent references needed."""
        sign = 1.0
        for node in reversed(path):
            node.visit_count += 1
            node.value_sum += sign * value
            sign = -sign

    def get_policy(self, temperature: float = 1.0) -> np.ndarray:
        """Return visit count distribution over children."""
        from ..network.encoder import _ACTION_SIZE_ACTUAL
        policy = np.zeros(_ACTION_SIZE_ACTUAL, dtype=np.float32)
        if not self.children:
            return policy
        actions = list(self.children.keys())
        visits = np.array([self.children[a].visit_count for a in actions], dtype=np.float32)
        if temperature == 0:
            best = actions[np.argmax(visits)]
            policy[best] = 1.0
        else:
            visits = visits ** (1.0 / temperature)
            visits /= visits.sum()
            for a, v in zip(actions, visits):
                policy[a] = v
        return policy
