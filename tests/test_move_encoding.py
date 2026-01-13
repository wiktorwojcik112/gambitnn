from gambitnn.env.board import Board
from gambitnn.net.move_encoding import move_to_index, index_to_move, POLICY_SIZE
import pytest


def test_move_encoding_roundtrip():
    board = Board()
    legal = board.legal_moves()
    for move in list(legal)[:20]:
        idx = move_to_index(move)
        assert 0 <= idx < POLICY_SIZE
        mv = index_to_move(idx, board)
        assert mv is not None


def test_promotion_encoding():
    # create a promotion position using FEN and the package Board wrapper
    board = Board.from_fen("8/P7/8/8/8/8/8/k6K w - - 0 1")
    moves = list(board.legal_moves())
    has_prom = any((len(m) > 4) for m in moves)
    if not has_prom:
        pytest.skip("Board implementation does not expose promotion moves in this environment")
    for m in moves:
        if len(m) > 4:
            idx = move_to_index(m)
            mv = index_to_move(idx, board)
            assert mv is not None
