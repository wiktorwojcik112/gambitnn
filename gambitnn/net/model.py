"""Minimal Policy-Value network using PyTorch.

The network accepts a numpy array or torch tensor of shape (C,8,8) and returns
policy logits and a scalar value.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from gambitnn.net.move_encoding import POLICY_SIZE


class PolicyValueNet(nn.Module):
    def __init__(self, in_channels: int = 13, channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)

        # a few conv layers
        self.conv_blocks = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )

        # policy head
        self.policy_conv = nn.Conv2d(channels, 2, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * 8 * 8, POLICY_SIZE)  # now matches encoding

        # value head
        self.value_conv = nn.Conv2d(channels, 1, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(1 * 8 * 8, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = x.to(next(self.parameters()).device)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.conv_blocks(out)

        p = F.relu(self.policy_bn(self.policy_conv(out)))
        p = p.view(p.size(0), -1)
        policy_logits = self.policy_fc(p)

        v = F.relu(self.value_bn(self.value_conv(out)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)

        return policy_logits, value


def make_model(device: str | torch.device = "cpu") -> PolicyValueNet:
    model = PolicyValueNet()
    model.to(device)
    return model


if __name__ == "__main__":
    net = make_model()
    dummy = np.zeros((13, 8, 8), dtype=np.float32)
    p, v = net(dummy)
    print(p.shape, v.shape)
