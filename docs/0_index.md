# GambitNN — Guided Learning Path

This is a step-by-step guide through the GambitNN codebase. Read the pages in
order to build an intuitive and practical understanding of how the parts fit
together and to be able to reimplement the system yourself.

Prerequisites
- Basic Python programming knowledge
- Elementary understanding of machine learning (neural nets, loss/optimization)
- Optional: familiarity with PyTorch and chess notation (UCI/algebraic)

Estimated total time: 2–4 hours (depending on depth and trying the examples)

Start here and follow the steps in order:

1. Step 1 — Architecture overview
   - File: `docs/architecture.md`
   - Goal: Understand the main components and how data flows between them.

2. Step 2 — Board wrapper and tensor encoding
   - File: `docs/board.md`
   - Goal: Learn how positions are represented and converted into network input.

3. Step 3 — Move encoding
   - File: `docs/move_encoding.md`
   - Goal: Learn the fixed-size policy encoding (from/to squares + promotions).

4. Step 4 — PolicyValueNet (model)
   - File: `docs/model.md`
   - Goal: Understand the neural network architecture and how it produces
     policy logits and a scalar value.

5. Step 5 — PUCT MCTS
   - File: `docs/mcts.md`
   - Goal: Study the search algorithm that turns priors and values into
     improved move distributions.

6. Step 6 — Training loop (self-play)
   - File: `docs/training.md`
   - Goal: Learn how to generate training targets from MCTS and how to train
     the network on them.

7. Step 7 — Play GUI (Tkinter)
   - File: `docs/play.md`
   - Goal: See how a user-facing GUI ties together model loading and MCTS to
     allow interactive play.

How to use this guide
- Read each step sequentially. Each page includes a short exercise or command
  you can run to consolidate learning.
- After Step 6 (Training) try the runnable examples in Step 9.

If you prefer a single-file reference, use `README.md`. The guide is aimed at
teaching you how the code works and how to re-create it from first principles.

Happy learning — start with Step 1: `docs/architecture.md`.
