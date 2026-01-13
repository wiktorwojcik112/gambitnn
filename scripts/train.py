"""Simple training scaffold using self-play + PUCT MCTS and PolicyValueNet.

This script is intentionally minimal and educative. It's not a production-grade
AlphaZero trainer, but it demonstrates the training loop and includes optional
Weights & Biases integration for live tracking.

Usage examples:
  # quick smoke-run (very small):
  python scripts/train.py --games 4 --simulations 10 --batch-size 8

  # enable wandb tracking (install wandb separately):
  python scripts/train.py --games 100 --simulations 50 --batch-size 32 --wandb --wandb-project gambitnn-demo

Notes:
- wandb support is optional; the script will run fine without wandb installed.
- Training here uses a single-threaded PUCT implementation in gambitnn.mcts.puct_mcts.
"""

from __future__ import annotations

# Ensure repository root is on sys.path so local package `gambitnn` can be imported
import sys
from pathlib import Path as _Path
_repo_root = _Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import argparse
import random
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim

# local imports (ensure repository root is on PYTHONPATH when running script)
from gambitnn.env.board import Board
from gambitnn.net.model import PolicyValueNet
from gambitnn.net.move_encoding import POLICY_SIZE, move_to_index
from gambitnn.mcts.puct_mcts import PUCT


def tensor_to_device(x, device):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).float().to(device)
    return x.to(device)


def play_self_game(net: PolicyValueNet, num_simulations: int = 25, device: str | torch.device = "cpu"):
    """
    Play a single self-play game using PUCT guided by `net`.
    Returns a list of training examples: (state_tensor, policy_target(np.array, POLICY_SIZE), value_target(float)).
    """
    net.eval()
    puct = PUCT(net, c_puct=1.0)
    board = Board()
    examples: List[Tuple[np.ndarray, np.ndarray, float]] = []

    while not board.is_game_over():
        # run MCTS
        mv, counts = puct.run(board, num_simulations=num_simulations)
        legal = list(board.legal_moves())
        # build policy target over full POLICY_SIZE
        policy_target = np.zeros(POLICY_SIZE, dtype=np.float32)
        # counts align with legal order
        for i, m in enumerate(legal):
            try:
                idx = move_to_index(m)
            except Exception:
                continue
            if idx < POLICY_SIZE:
                policy_target[idx] = float(counts[i])
        s = policy_target.sum()
        if s > 0:
            policy_target /= s
        else:
            # fallback uniform over legal moves
            for i, m in enumerate(legal):
                idx = move_to_index(m)
                policy_target[idx] = 1.0 / len(legal)

        # save state and policy target
        state = board.to_tensor()
        examples.append((state.astype(np.float32), policy_target, None))

        # play selected move
        try:
            board.push(mv)
        except Exception:
            # if pushing UCI string fails, try python-chess move building
            try:
                import chess as _chess

                board.push(_chess.Move.from_uci(mv))
            except Exception:
                # if still failing, pick a legal move at random as fallback
                lm = random.choice(legal)
                try:
                    board.push(lm)
                except Exception:
                    # give up (shouldn't happen with python-chess)
                    break

    # final game result: +1 white win, -1 black win, 0 draw
    try:
        z = board.result()
    except Exception:
        z = 0

    # assign value targets per position (from perspective of player to move at that state)
    labeled: List[Tuple[np.ndarray, np.ndarray, float]] = []
    for state, policy, _ in examples:
        # state has side-to-move plane at index 12 set to 1 for white to move
        side_plane = state[12]
        white_to_move = bool(side_plane.max() > 0.5)
        if z == 0:
            value = 0.0
        else:
            # z is +1 for white win, -1 for black win
            value = float(z if white_to_move else -z)
        labeled.append((state, policy, value))
    return labeled


def train(
    device: str | torch.device = "cpu",
    games: int = 100,
    num_simulations: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    wandb_config: dict | None = None,
):
    device = torch.device(device)
    net = PolicyValueNet()
    net.to(device)
    opt = optim.Adam(net.parameters(), lr=lr)

    # optional wandb
    use_wandb = wandb_config is not None and wandb_config.get("enabled", False)
    if use_wandb:
        try:
            import wandb

            wandb.init(project=wandb_config.get("project", "gambitnn"), name=wandb_config.get("name"))
            wandb.config.update({"games": games, "simulations": num_simulations, "batch_size": batch_size, "lr": lr})
        except Exception:
            print("Failed to initialize wandb; continuing without tracking")
            use_wandb = False

    all_losses = []

    for g in range(1, games + 1):
        # self-play a single game
        examples = play_self_game(net, num_simulations=num_simulations, device=device)
        if not examples:
            continue

        # train on collected examples (one epoch over examples)
        net.train()
        random.shuffle(examples)
        states = np.stack([ex[0] for ex in examples])
        policies = np.stack([ex[1] for ex in examples])
        values = np.array([ex[2] for ex in examples], dtype=np.float32)

        dataset_size = len(examples)
        losses = []
        for start in range(0, dataset_size, batch_size):
            end = min(start + batch_size, dataset_size)
            xb = tensor_to_device(states[start:end], device)
            pb = tensor_to_device(policies[start:end], device)
            vb = tensor_to_device(values[start:end], device)

            opt.zero_grad()
            logits, pred_v = net(xb)
            # policy loss: cross-entropy with target distribution
            logp = F.log_softmax(logits, dim=1)
            policy_loss = - (pb * logp).sum(dim=1).mean()
            value_loss = F.mse_loss(pred_v.squeeze(-1), vb)
            loss = policy_loss + value_loss
            loss.backward()
            opt.step()
            losses.append(loss.item())

        avg_loss = float(np.mean(losses)) if losses else 0.0
        all_losses.append(avg_loss)

        # logging
        print(f"Game {g}/{games}: examples={len(examples)}, loss={avg_loss:.4f}")
        if use_wandb:
            import wandb

            wandb.log({"game": g, "loss": avg_loss, "examples": len(examples)})

    # final save of model weights
    model_path = Path("models")
    model_path.mkdir(exist_ok=True)
    out = model_path / "policy_value_final.pt"
    torch.save(net.state_dict(), out)
    print("Saved model to:", out)
    if use_wandb:
        wandb.save(str(out))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--simulations", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging if installed")
    parser.add_argument("--wandb-project", type=str, default="gambitnn", help="W&B project name")
    parser.add_argument("--wandb-name", type=str, default=None, help="W&B run name")
    args = parser.parse_args(argv)

    wandb_cfg = None
    if args.wandb:
        wandb_cfg = {"enabled": True, "project": args.wandb_project, "name": args.wandb_name}

    train(device=args.device, games=args.games, num_simulations=args.simulations, batch_size=args.batch_size, lr=args.lr, wandb_config=wandb_cfg)


if __name__ == "__main__":
    main()

