# GambitNN

A small educational reinforcement-learning-based chess engine using PyTorch.

This repository provides a compact, well-structured starting point for building
an AlphaZero-style chess agent: a Policy-Value neural network, a PUCT MCTS
implementation, and small utilities for training and playing.

This engine was entirely written by AI, but documented so that everyone can understand
how it works. It's currently work in progress.

Documentation
----------
`docs/` contains a step-by-step guided learning path through the codebase explaining
how everything works.

Quickstart
----------
1. Create a virtual environment and activate it:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install Python dependencies (install `torch` separately if needed for your
platform):

```bash
pip install -r requirements.txt
# Example: CPU-only PyTorch (adjust for your platform)
pip install --index-url https://download.pytorch.org/whl/cpu torch
```

3. Run the test suite to verify the installation:

```bash
pytest -q
```

Play with the agent (GUI)
-------------------------
A small Tkinter-based GUI lets you play against the current agent.

- Run the GUI (AI defaults to black):

```bash
python scripts/play.py --color black
```

- Load a saved model (state_dict) into the GUI:

```bash
python scripts/play.py --color black --model models/policy_value_final.pt
```

Notes:
- The GUI uses `python-chess` if installed; otherwise a small fallback board is used
  for basic experimentation.
- Tkinter is typically available in system Python. On macOS you may need
  additional tcl/tk support depending on your Python distribution.

Training (self-play + MCTS)
---------------------------
A minimal training scaffold is provided at `scripts/train.py`. It performs
self-play using the repository's `PUCT` MCTS and trains the `PolicyValueNet`
on the generated examples (policy + value loss).

Basic example (small / fast):

```bash
python scripts/train.py --games 10 --simulations 20 --batch-size 16 --device cpu
```

Enable Weights & Biases tracking (optional):

```bash
pip install wandb
wandb login
python scripts/train.py --games 100 --simulations 50 --batch-size 32 --wandb --wandb-project gambitnn-demo
```

- The trainer saves the final model state_dict to `models/policy_value_final.pt`.
- Wandb integration is optional and only used if `--wandb` is passed and the
  `wandb` package initializes successfully.

Model format & loading
----------------------
- Models are saved as PyTorch state dictionaries (`torch.save(net.state_dict(), path)`).
- Both the play GUI and training script accept a path to a saved model; the GUI
  will attempt to load the state_dict into the repository `PolicyValueNet`.

Developer notes
---------------
- Package layout:
  - `gambitnn/env/` — board wrapper (uses `python-chess` if available)
  - `gambitnn/net/` — network definition and move encoding
  - `gambitnn/mcts/` — PUCT MCTS implementation
  - `scripts/` — utilities (play, train)
  - `tests/` — unit tests

- Recommended workflow for iterative development:
  1. Write or modify code in `gambitnn/`.
  2. Run unit tests: `pytest -q`.
  3. Try quick self-play with `scripts/train.py` using small `--games` and
     `--simulations` to validate behavior.
  4. Use `scripts/play.py` for manual inspection / debugging.

Contributing
------------
Contributions, bug reports and improvements are welcome. Keep changes small
and include tests where appropriate.

License
-------
This project is provided for educational purposes. Check the repository root
for a license file if you plan to reuse code in other projects.
