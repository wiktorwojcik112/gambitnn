import numpy as np
from gambitnn.env.board import Board
from gambitnn.mcts.mcts import run_mcts


def test_mcts_smoke():
    b = Board()
    move, visits = run_mcts(b, None, num_simulations=10)
    assert isinstance(move, str)
    assert visits.shape[0] == len(b.legal_moves())

