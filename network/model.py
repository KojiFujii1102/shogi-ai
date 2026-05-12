"""AlphaZero-style ResNet for Shogi. Policy + Value dual heads."""
import torch
import torch.nn as nn
import torch.nn.functional as F

# State tensor shape: (44, 9, 9)
#   Planes 0-13: black pieces on board (14 piece kinds)
#   Planes 14-27: white pieces on board
#   Plane 28: current side to move (all 1 = black, all 0 = white)
#   Planes 29-42: hand pieces (7 types x 2 colors, black=29-35, white=36-42)
#   Plane 43: repetition count normalized [0,1] for 千日手 detection
STATE_CHANNELS = 29 + 14 + 1  # 44 total

# Flat action encoding:
#   Board: from_flat(81) * 162 + to_flat(81) * 2 + promo(0/1) -> max 13122
#   Drops: 13122 + pt(7) * 81 + to_flat -> max 13689
ACTION_SIZE = 81 * 81 * 2 + 7 * 81  # 13689


_bn_warn_count = 0  # グローバルカウンター（過剰ログ防止）


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        global _bn_warn_count
        residual = x

        # bn1の統計値チェック（eval時のrunning_varが異常に小さいと出力が爆発する）
        if not self.training and _bn_warn_count < 20:
            rv = self.bn1.running_var
            min_rv = rv.min().item() if rv is not None else -1.0
            if min_rv < 1e-4:
                _bn_warn_count += 1
                max_rv = rv.max().item() if rv is not None else -1.0
                print(f"[BN-WARN] bn1 running_var min={min_rv:.2e}  "
                      f"max={max_rv:.2e}  "
                      f"gamma_max={self.bn1.weight.abs().max().item():.2e}",
                      flush=True)

        x = F.relu(self.bn1(self.conv1(x)))

        # bn1出力の最大値チェック（conv2への入力が爆発していないか）
        if not self.training and _bn_warn_count < 20:
            out_max = x.abs().max().item()
            if out_max > 100.0:
                _bn_warn_count += 1
                print(f"[BN-WARN] bn1 output max={out_max:.2e} → conv2への入力が巨大",
                      flush=True)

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

    def log_bn_stats(self):
        """各BatchNorm層のrunning_varを1行で出力する（イテレーション開始時の診断用）。"""
        import math
        lines = []
        for name, module in self.named_modules():
            if isinstance(module, nn.BatchNorm2d) and module.running_var is not None:
                rv = module.running_var
                mn, mx = rv.min().item(), rv.max().item()
                lines.append(f"{name}: var=[{mn:.3f},{mx:.3f}] σ=[{math.sqrt(mn+1e-5):.3f},{math.sqrt(mx+1e-5):.3f}]")
        print("[BN-STATS] " + "  |  ".join(lines), flush=True)

    def predict(self, state_tensor: torch.Tensor):
        """state_tensor: (STATE_CHANNELS, 9, 9), returns (policy_probs, value_scalar)."""
        with torch.no_grad():
            logits, value = self.forward(state_tensor.unsqueeze(0))
            policy = torch.softmax(logits, dim=1).squeeze(0)
        return policy.cpu().numpy(), float(value.squeeze().cpu())
