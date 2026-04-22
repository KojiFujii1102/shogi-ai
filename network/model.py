"""AlphaZero-style ResNet for Shogi. Policy + Value dual heads."""
import torch
import torch.nn as nn
import torch.nn.functional as F

# State tensor shape: (29, 9, 9)
#   Planes 0-13: black pieces on board (14 piece kinds)
#   Planes 14-27: white pieces on board
#   Plane 28: current side to move (all 1 = black, all 0 = white)
# +14 planes for hand pieces (7 types x 2 colors), encoded as value/18.0
STATE_CHANNELS = 29 + 14  # 43 total

# Flat action encoding:
#   Board: from_flat(81) * 162 + to_flat(81) * 2 + promo(0/1) -> max 13122
#   Drops: 13122 + pt(7) * 81 + to_flat -> max 13689
ACTION_SIZE = 81 * 81 * 2 + 7 * 81  # 13689


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class ShogiNet(nn.Module):
    def __init__(self, num_res_blocks: int = 10, channels: int = 128):
        super().__init__()
        self.conv_in = nn.Conv2d(STATE_CHANNELS, channels, 3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(channels)
        self.res_blocks = nn.Sequential(*[ResBlock(channels) for _ in range(num_res_blocks)])

        # Policy head
        self.policy_conv = nn.Conv2d(channels, 32, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * 9 * 9, ACTION_SIZE)

        # Value head
        self.value_conv = nn.Conv2d(channels, 4, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(4)
        self.value_fc1 = nn.Linear(4 * 9 * 9, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x):
        x = F.relu(self.bn_in(self.conv_in(x)))
        x = self.res_blocks(x)

        # Policy
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.view(p.size(0), -1)
        policy_logits = self.policy_fc(p)

        # Value
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))

        return policy_logits, value

    def predict(self, state_tensor: torch.Tensor):
        """state_tensor: (STATE_CHANNELS, 9, 9), returns (policy_probs, value_scalar)."""
        self.eval()
        with torch.no_grad():
            x = state_tensor.unsqueeze(0)
            logits, value = self.forward(x)
            policy = torch.softmax(logits, dim=1).squeeze(0)
        return policy.cpu().numpy(), float(value.squeeze())
