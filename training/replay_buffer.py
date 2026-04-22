"""Experience replay buffer for self-play data."""
import numpy as np
import pickle
from pathlib import Path
from collections import deque
from typing import List, Tuple


class ReplayBuffer:
    def __init__(self, max_size: int = 200_000, data_dir: str = 'data'):
        self.buffer = deque(maxlen=max_size)
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

    def add_game(self, game_data: List[Tuple]):
        """Add list of (state_tensor, policy, value) tuples from one game."""
        for item in game_data:
            self.buffer.append(item)

    def sample(self, batch_size: int):
        """Return (states, policies, values) as numpy arrays."""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, policies, values = [], [], []
        for i in indices:
            s, p, v = self.buffer[i]
            states.append(s)
            policies.append(p)
            values.append(v)
        return np.array(states), np.array(policies), np.array(values, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.buffer)

    def save(self, filename: str = 'buffer.pkl'):
        with open(self.data_dir / filename, 'wb') as f:
            pickle.dump(list(self.buffer), f)
        print(f"Buffer saved: {len(self.buffer)} samples")

    def load(self, filename: str = 'buffer.pkl'):
        path = self.data_dir / filename
        if path.exists():
            with open(path, 'rb') as f:
                data = pickle.load(f)
            self.buffer = deque(data, maxlen=self.buffer.maxlen)
            print(f"Buffer loaded: {len(self.buffer)} samples")
