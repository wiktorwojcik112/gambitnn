# Step 5 — PUCT MCTS (Monte Carlo Tree Search)

## Summary

This step dives into the PUCT MCTS implementation and explains selection,
expansion, evaluation, and backup used to convert network priors and values into
improved move distributions.

## What MCTS does

- Monte Carlo Tree Search estimates which move is the strongest from a given
  position by repeated simulated play.
- The implementation stores a tree of `Node` objects. Each `Node` contains:
  - `visit_count` (N)
  - `total_value` (sum of backed-up values, used to compute Q=N^{-1} * total)
  - `prior` (P) — probability returned by the network at expansion
  - `children` — map from action index to child `Node`

## PUCT selection rule

- When selecting a child, PUCT chooses the action maximizing:

  Q(a) + U(a)

  where
  - Q(a) is the average value of the child (total_value / visit_count)
  - U(a) = c_puct * P(a) * sqrt(sum_N) / (1 + N(a))
  - sum_N is total visits of the parent node

- `c_puct` is a tunable constant that controls exploration; larger values
  encourage exploring less-visited moves.

## Algorithm outline

1. Initialize root node and expand it using the network to get priors and a value.
2. Repeat `num_simulations` times:
   - Start at root and descend using PUCT until reaching a leaf.
   - If leaf is non-terminal, expand it using the network; add children with priors.
   - Evaluate terminal positions via the board `result()` if available; otherwise backup network value.
   - Backpropagate the value up the path, flipping sign at each step (because value is from the perspective of the player to move).
3. After all simulations, the visit counts of root children are used as the policy target and to pick the move (argmax of visits).

## Integration with the neural network

- `_evaluate(board)` builds a tensor from the board and calls `net(x)` to obtain `logits` and `value`.
- `_policy_from_logits` converts logits to probabilities (softmax) and restricts them to legal moves by iterating `board.legal_moves()` and reading the corresponding indices.
- This ensures that priors on illegal moves are zero and priors on legal moves are renormalized.

## Practical details

- The `index_to_move` function may return `None` if the move encoded by an index is illegal in the given position. The MCTS code handles this gracefully.
- The tree does not implement virtual loss, parallelization, or a transposition table; it's a single-threaded, educational implementation.
- For match play, many AlphaZero implementations add a small temperature parameter and sample moves early in the game; this simple implementation selects the most visited move.

Previous: `docs/model.md` (Step 4)

Next: `docs/training.md` (Step 6) — how MCTS outputs are turned into training targets.
