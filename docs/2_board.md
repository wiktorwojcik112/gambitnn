# Step 2 — Board wrapper and tensor encoding

Summary

This step explains the `Board` wrapper used across the project and the
13-plane tensor representation used as the neural network input.

Why a wrapper?

- The rest of the repository expects a small, consistent `Board` API:
  - `legal_moves()` → returns list of UCI move strings or `Move`-like objects
  - `push(move)` → apply a move (UCI string or Move object)
  - `is_game_over()` → whether the game finished
  - `result()` → final game result: +1, -1, or 0
  - `to_tensor()` → convert position to a tensor the neural net accepts
  - `copy()` → deep copy of the board

- Using `python-chess` gives correctness and a useful API. But for portability,
  a tiny fallback implementation is included for tests and early development.

Overview of the two implementations

1. `python-chess` based `Board` (preferred):
   - Wraps `chess.Board()`.
   - `legal_moves()` returns UCI strings.
   - `push(move_uci)` validates legal moves and applies them.
   - `to_tensor()` builds a NumPy array of shape `(13,8,8)`:
     - 12 planes for pieces: 6 piece types × 2 colors.
       - Plane order: white pawn, white knight, white bishop, white rook, white queen, white king,
         followed by the same six for black.
     - 1 plane for side-to-move: all ones if white to move, zeros if black.
   - The mapping from square to tensor indices is consistent with the network's conv architecture.

2. Fallback `Board`:
   - Minimal behavior that supports tests without `python-chess`.
   - Uses a simple list of applied UCI strings and accepts moves without legality checks.
   - `to_tensor()` returns a zero tensor (or simple placeholder) because encoding a full legal chess state without a full engine is out of scope.

Board to tensor details (the representation used by `PolicyValueNet`):

- Shape: (13, 8, 8)
- Planes 0-11: binary planes for presence of a piece type
  - plane 0: white pawn
  - plane 1: white knight
  - plane 2: white bishop
  - plane 3: white rook
  - plane 4: white queen
  - plane 5: white king
  - plane 6-11: black pieces in the same order
- Plane 12: side-to-move (all ones if white to move, zeros if black)

Algebraic square mapping

- The code maps algebraic squares `a1`..`h8` to a zero-based square index 0..63.
- Square indexing: rank-major with file as the fastest-moving element (rank*8 + file), matching python-chess's `Square` numbering.

Practical notes

- If you plan to train seriously, install `python-chess` to get accurate legal moves and full FEN support:
  ```bash
  pip install python-chess
  ```
- The fallback board is intentionally simple and cannot be used for reliable training; it's only for lightweight CI/tests when dependencies are not available.

Previous: `docs/architecture.md` (Step 1)

Next: `docs/move_encoding.md` (Step 3) — the fixed-size action encoding used by the policy head.
