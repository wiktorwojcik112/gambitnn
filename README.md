# GambitNN

A small educational reinforcement-learning-based chess engine using PyTorch.

This repository contains a minimal, well-structured starting point for building a chess AI (see `PLAN.md` for the high-level plan).

Quickstart

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run tests:

```bash
pytest -q
```

Project layout

- gambitnn/: main package
  - env/: board representation and rules
  - net/: neural network model(s)
  - mcts/: Monte-Carlo Tree Search
  - utils/: helpers
- tests/: unit tests

Next steps

- Implement training loop, self-play, and evaluation harness.

