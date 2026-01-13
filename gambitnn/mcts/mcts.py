"""MCTS public API that uses PUCT implementation when a network is provided,
otherwise falls back to a simple uniform random policy.
"""

from typing import Tuple
import numpy as np

try:
    from gambitnn.mcts.puct_mcts import PUCT
    HAVE_PUCT = True
except Exception:
    HAVE_PUCT = False


def run_mcts(board, net, num_simulations: int = 50) -> Tuple[str, np.ndarray]:
    """Run MCTS: if net is provided and PUCT available use that, else random move."""
    if net is not None and HAVE_PUCT:
        puct = PUCT(net)
        return puct.run(board, num_simulations=num_simulations)

    # fallback: uniform random selection
    legal = board.legal_moves()
    if not legal:
        raise RuntimeError("No legal moves available")
    idx = np.random.randint(0, len(legal))
    visit_counts = np.ones(len(legal), dtype=np.float32)
    return legal[idx], visit_counts
