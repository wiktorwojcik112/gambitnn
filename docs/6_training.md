# Step 6 — Training: self-play and learning from search (detailed)

Summary

This step completes the training documentation by giving a precise, step-by-step
explanation of how self-play data is generated with MCTS, how we form policy and
value targets, the math behind the training objective, and what each meaningful
parameter does (e.g., `batch-size`, `simulations`, `games`). The goal is that
after reading this you'll be able to reproduce the trainer or adapt it for
experiments.

Contents
- Intuition recap
- End-to-end training loop (pseudocode)
- Detailed explanation of targets
- Losses and optimization
- Meaningful parameters (and their tradeoffs)
- Practical examples & recommended starting values
- Checkpoints, reproducibility, and debugging tips

---

Intuition recap

Training follows the AlphaZero principle:
- Use the current neural network to guide MCTS (priors and leaf values).
- Run MCTS at each position to obtain a stronger move distribution than the
  raw network.
- Use that search-produced distribution as the policy target and the final
  game result as the value target.
- Train the network to predict these targets. Repeat.

This produces a bootstrapping loop: better networks yield better searches which
produce better training targets.

End-to-end training loop (pseudocode)

```text
for game_idx in range(1, G+1):                      # G = --games
    examples = []                                   # list of (state, policy_target, value_target)
    board = initial_position()

    while not board.is_game_over():
        # 1) Run MCTS using current network
        move, visit_counts = run_mcts(board, net, num_simulations=S)

        # 2) Build policy target from visit_counts
        pi = normalize(visit_counts)

        # 3) Save state and policy target
        state_tensor = board.to_tensor()
        examples.append((state_tensor, pi, None))

        # 4) Play the selected move (usually the argmax of visits)
        board.push(move)

    # 5) Game finished → get final result z in {-1,0,1}
    for state, pi, _ in examples:
        # value from perspective of player to move at stored state
        z = final_result_from_perspective(state, board.result())
        store (state, pi, z) in training dataset

    # 6) Train the network on the collected examples (one epoch / multiple batches)
    train_on_examples(examples, batch_size=B, lr, optimizer)

    # Optionally: save checkpoint, evaluate, log to wandb
```

Detailed explanation of targets

Policy target (π)

- At each position we run `S` MCTS simulations and collect visit counts N_i for
  each legal move i. The raw, unnormalized target is N_i.
- We convert counts to a probability distribution by normalizing:

  π_i = N_i / \sum_j N_j

- Intuition: MCTS explores the game tree and concentrates visits on promising
  moves; the visit distribution is typically stronger than a single network
  pass because it simulates outcomes from each candidate move.

Value target (z)

- After the self-play game finishes we obtain the final game result `R` from
  the `Board` API: +1 if White wins, -1 if Black wins, 0 for draw.
- For every stored position we compute `z` as the final result from the
  perspective of the player who was to move at that position. If the stored
  state had White to move and `R=+1` then `z=+1`; if the stored state had
  Black to move and `R=+1` then `z=-1` (flip sign for the other color).

Why use these targets?
- π captures the improved distribution found by search (spatial credit assignment
  across moves).
- z gives a long-term outcome label for the current position.

Loss functions and training step

Let the network outputs for a batch be:
- logits z(x;θ) (raw policy scores) and
- value v(x;θ) (scalar, tanh-squashed to [-1,1]).

Loss components per example:
- Policy loss (cross-entropy with target π):
  L_policy = - \sum_i π_i * log p_i, where p = softmax(z).
- Value loss (MSE):
  L_value = (v - z_target)^2.

Batch loss: average over examples in the batch:

L_batch = mean(L_policy + L_value)

Optimization: compute gradients ∇_θ L_batch and apply Adam/SGD updates.

Important implementation notes
- Use `log_softmax` and multiply by π to compute policy_loss stably.
- Convert NumPy arrays to torch tensors and move them to device (CPU/GPU) before
  computing network outputs.

Meaningful parameters: what they do and tradeoffs

1) `--games` (G)
- Meaning: number of self-play games to generate and then train on in this run.
- Effect:
  - More games → more unique positions seen → better data coverage.
  - Larger G increases wall-clock time linearly.
- Tradeoff:
  - Small G (e.g., 1–10) is useful for development and debugging.
  - Large G (hundreds or thousands) required for meaningful learning in practice.

2) `--simulations` (S)
- Meaning: number of MCTS simulations per move in self-play.
- Effect:
  - Higher S makes the MCTS visit distribution π a stronger, less noisy
    signal (search is deeper and more accurate) — thus better training targets.
  - But each simulation requires evaluating nodes and pushing moves, so S is
    the biggest driver of compute time.
- Tradeoff:
  - Small S (e.g., 5–50) is good for quick experiments and laptops.
  - Large S (e.g., 800–1600) is used in strong AlphaZero-style training on
    powerful hardware. Choose S to balance compute budget and target quality.

3) `--batch-size` (B)
- Meaning: number of training examples processed at once during optimizer step.
- Effect:
  - Larger batch-size improves the gradient estimate (lower variance) and can
    give faster wall-clock throughput on GPU but uses more memory.
  - Smaller batch-size gives noisier gradients but more frequent weight updates.
- Tradeoff:
  - For CPU or small memory GPUs, choose small batches (e.g., 16–64).
  - For larger setups, increase batch size to utilize GPU throughput (128+).

4) `--lr` (learning rate)
- Meaning: step size for optimizer (Adam). Controls how big parameter updates are.
- Effect:
  - Too large → training unstable or diverge.
  - Too small → slow progress.
- Typical approach: start with a moderate lr (e.g., 1e-3) and reduce if unstable.

5) `--device` (cpu / cuda)
- Meaning: where tensors and model live. GPU accelerates forward/backward.
- Effect: GPU dramatically speeds up network evaluation and training, but MCTS
  involves many small, sequential forward passes — mixed CPU/GPU pipelines
  or batching node evaluations can give better performance.

6) `--wandb` and logging
- --wandb toggles sending simple metrics (per-game loss) to Weights & Biases
  if installed. Useful for monitoring runs remotely.

Other parameters (not in the simple script but common in production)
- Replay buffer size: how many past games to store for sampling.
- Number of training epochs per collected example: train more passes over the
  buffer for stability.
- Temperature and exploration schedule for early-game move sampling.

Practical examples & recommended starting values

- Quick smoke test (fast):

```bash
python scripts/train.py --games 1 --simulations 5 --batch-size 4 --device cpu
```

- Small dev run (iterative experimentation):

```bash
python scripts/train.py --games 20 --simulations 25 --batch-size 32 --device cpu
```

- Larger run for meaningful learning (requires compute):

```bash
python scripts/train.py --games 1000 --simulations 400 --batch-size 256 --device cuda:0
```

Notes:
- The last example assumes multi-hour/days runs and GPUs. Adjust according to
  hardware and patience.

Checkpointing, resumption and reproducibility

- Checkpointing: save model state_dict frequently (every N games) so you can
  resume training after interruption. Also save optimizer state for exact
  resumption.

- Reproducibility: set seeds for `random`, `numpy`, and `torch`. However, full
  determinism can be hard when using GPUs and multi-threading. For reproducible
  short experiments set seeds and run on CPU.

Debugging tips

- If losses are NaN or diverge:
  - Reduce `--lr` by 10x and retry.
  - Lower batch-size if GPU memory is exhausted.
  - Check that policy targets are valid distributions (sum to 1) and not all zeros.

- If training is too slow:
  - Reduce `--simulations` and `--games` for dev runs.
  - Move model to GPU (`--device cuda:0`) and prefer larger batch sizes.

- Validate MCTS behavior:
  - Run `scripts/train.py` with very small S (e.g., 1) and inspect moves to ensure
    legal move handling is correct.

Wrap-up and further improvements

- The provided trainer is intentionally minimal. For stronger/longer training
  you should add a replay buffer that stores many games and samples batches
  widely across time. Use multiple self-play workers to parallelize MCTS
  generation and a central trainer that consumes the buffer.

- Consider additional losses or regularization (e.g., L2 weight decay).

- Use wandb or other tracking to visualize learning curves, and periodically
  evaluate the agent's Elo or win-rate against fixed opponents.

Previous: `docs/mcts.md` (Step 5)

Next: `docs/play.md` (Step 7)

