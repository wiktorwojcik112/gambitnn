# Step 3 — Move encoding

Summary

This step describes the fixed-size deterministic encoding from moves (UCI
strings / Move objects) to a policy index the network can output.

# Move encoding

This page documents `gambitnn/net/move_encoding.py`, the deterministic mapping
between moves (UCI strings or Move-like objects) and a fixed policy index.

Why a deterministic fixed-size encoding?

- Neural network outputs must have a fixed size. Chess has a variable number of
  legal moves per position, so we map the whole move space to a fixed index set.
- The encoding is simple and covers all possible from->to squares plus promotion
  types. It is not the most compact representation, but it is straightforward and
  deterministic.

Encoding scheme

- We use three dimensions:
  - from_square: 0..63 (64 possibilities)
  - to_square: 0..63 (64 possibilities)
  - promotion: 0..4 (5 possibilities) — 0 means no promotion, 1=queen, 2=rook, 3=bishop, 4=knight
- POLICY_SIZE = 64 * 64 * 5 = 20,480

Index calculation

- index = from_sq * (NUM_TO * NUM_PROMO) + to_sq * NUM_PROMO + promo_code
  - NUM_TO = 64, NUM_PROMO = 5
- This stores moves grouped by from-square, then to-square, then promotion.

Parsing and normalization

- `uci_to_parts(uci)` parses strings like `e2e4` or `e7e8q` into `(from_sq, to_sq, promo)` where `promo` is a character like `'q'` or `None`.
- `move_to_index(move)` accepts either a string or a move-like object with attributes `from_square`, `to_square`, and optional `promotion`.
- `index_to_move(index, board)` converts an index back to a UCI string and returns `None` if the resulting UCI isn't legal in the given board (the function checks `board.legal_moves()`). If the promotion move is illegal but the non-promotion variant is legal (rare corner cases), the code also tries the non-promotion form.

Why check legality in `index_to_move`?

- The encoding covers many impossible moves (e.g., moving a pawn from an empty square). When converting back to a playable move we must ensure the chosen index refers to a legal move in the current position. MCTS only adds children for legal move indices (via the board wrapper's `legal_moves()`), but other utilities may call `index_to_move` and expect a legality check.

Practical notes

- This encoding is large (20k outputs) but simple; the network's final linear layer maps an internal feature vector to these logits. If you need a smaller policy head, consider compressing the action space using (from,to) pairs plus relative moves, or a chess-specific factorized encoding.

Previous: `docs/board.md` (Step 2)

Next: `docs/model.md` (Step 4) — how the network consumes the 13-plane state and produces policy logits.
