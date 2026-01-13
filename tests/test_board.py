import pytest
from gambitnn.env.board import Board


def test_initial_legal_moves():
    b = Board()
    moves = b.legal_moves()
    assert len(moves) > 0


def test_push_and_fen():
    b = Board()
    moves = b.legal_moves()
    b.push(moves[0])
    assert isinstance(b.fen(), str)


def test_game_over_result():
    # simple checkmate position: Fool's mate (after moves: f2f3 e7e5 g2g4 Qh4#)
    b = Board()
    b.push("f2f3")
    b.push("e7e5")
    b.push("g2g4")
    b.push("d8h4")
    assert b.is_game_over()
    assert b.result() == -1 or b.result() == 0 or b.result() == 1

