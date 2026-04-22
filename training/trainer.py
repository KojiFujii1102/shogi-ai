"""Neural network training loop."""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from typing import Optional
from ..network.model import ShogiNet
from .replay_buffer import ReplayBuffer


class Trainer:
    def __init__(self, model: ShogiNet, device: str = 'cpu',
                 lr: float = 1e-3, weight_decay: float = 1e-4,
                 models_dir: str = 'models'):
        self.model = model
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=50, gamma=0.5)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        self.iteration = 0

    def train_step(self, buffer: ReplayBuffer, batch_size: int = 256,
                   num_batches: int = 100) -> dict:
        if len(buffer) < batch_size:
            print(f"Buffer too small ({len(buffer)} < {batch_size}), skipping training.")
            return {}

        self.model.train()
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0

        for _ in range(num_batches):
            states, policies, values = buffer.sample(batch_size)

            state_t = torch.tensor(states, dtype=torch.float32, device=self.device)
            policy_t = torch.tensor(policies, dtype=torch.float32, device=self.device)
            value_t = torch.tensor(values, dtype=torch.float32, device=self.device).unsqueeze(1)

            policy_logits, value_pred = self.model(state_t)

            # Policy loss: cross-entropy with soft targets
            log_probs = torch.log_softmax(policy_logits, dim=1)
            # Only compute loss over the model's action size
            min_size = min(log_probs.shape[1], policy_t.shape[1])
            policy_loss = -(policy_t[:, :min_size] * log_probs[:, :min_size]).sum(dim=1).mean()

            # Value loss: MSE
            value_loss = nn.functional.mse_loss(value_pred, value_t)

            loss = policy_loss + value_loss

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()

        self.scheduler.step()
        n = num_batches
        metrics = {
            'loss': total_loss / n,
            'policy_loss': total_policy_loss / n,
            'value_loss': total_value_loss / n,
        }
        return metrics

    def save(self, tag: str = ''):
        name = f"model_{self.iteration:04d}{('_' + tag) if tag else ''}.pt"
        path = self.models_dir / name
        torch.save({
            'iteration': self.iteration,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
        }, path)
        # Also save as latest
        torch.save(self.model.state_dict(), self.models_dir / 'latest.pt')
        print(f"Model saved: {path}")
        return path

    def load_latest(self) -> bool:
        path = self.models_dir / 'latest.pt'
        if path.exists():
            self.model.load_state_dict(torch.load(path, map_location=self.device))
            self.model.to(self.device)
            print(f"Model loaded from {path}")
            return True
        return False
