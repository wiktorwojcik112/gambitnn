# Step 1 — Architecture Overview

Summary

This step gives a high-level overview of the GambitNN system and the main
components you'll study in subsequent steps.

This repository implements a small AlphaZero-inspired chess agent. The design is intentionally compact to make each piece easy to understand and modify.

High-level components

- `gambitnn/env/board.py` — Board wrapper that provides a small, consistent API for the rest of the code. Uses `python-chess` if available; otherwise a simple fallback.
- `gambitnn/net/` — Policy-Value network and move encoding:
  - `model.py` — `PolicyValueNet`, a small convolutional neural network that outputs policy logits and a scalar value.
  - `move_encoding.py` — deterministic encoding from moves to indices and back (maps UCI strings or move objects to an index in a fixed-size action space).
- `gambitnn/mcts/puct_mcts.py` — A compact PUCT MCTS implementation that uses network priors and values for expansion and backup.
- `scripts/train.py` — Minimal self-play training script that generates data with MCTS and trains the network.
- `scripts/play.py` — Tkinter GUI to play against the current agent.

Data flow (one training iteration)

1. The `train` script calls `play_self_game`, which uses the current `PolicyValueNet` wrapped in `PUCT` MCTS to self-play one game.
2. At each position, MCTS returns a move and visit counts. We store the position tensor + normalized visit counts as a policy target.
3. When the game ends, the final result (win/loss/draw) is used to create value targets for each stored position.
4. We then train `PolicyValueNet` on the collected positions using combined policy and value loss.

Why this design

- Keeping a small, clear `Board` wrapper allows tests and the rest of the code to function even without external `python-chess` dependency.
- Separating move encoding from the network means the network can have a fixed-size output independent of legal moves at a specific position; legality is enforced by MCTS and the board wrapper.
- Using MCTS with network priors combines fast, informed move selection with deeper search.

Next: `docs/board.md` (Step 2) — open that file to learn how positions are
encoded for the network.
