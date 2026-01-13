import torch
import numpy as np
from gambitnn.net.model import PolicyValueNet
from gambitnn.mcts.puct_mcts import PUCT
from gambitnn.env.board import Board


def test_puct_smoke():
    model = PolicyValueNet()
    board = Board()
    puct = PUCT(model, c_puct=1.0)
    move, visits = puct.run(board, num_simulations=10)
    assert isinstance(move, str)
    assert isinstance(visits, np.ndarray)
    assert visits.shape[0] == len(list(board.legal_moves()) )
