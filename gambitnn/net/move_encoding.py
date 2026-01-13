"""Deterministic move encoding for policy outputs.

Encoding uses from_square (0-63), to_square (0-63), promotion type (0=no promo,1=Q,2=R,3=B,4=N)
Total size = 64 * 64 * 5 = 20480.

This module accepts either python-chess Move objects or UCI strings. It returns
UCI strings from index_to_move to keep interfaces compatible with the lightweight
Board wrapper used in this repo when python-chess is not installed.
"""

from __future__ import annotations

from typing import Optional

NUM_FROM = 64
NUM_TO = 64
NUM_PROMO = 5
POLICY_SIZE = NUM_FROM * NUM_TO * NUM_PROMO

PROMO_CHAR_TO_CODE = {None: 0, "q": 1, "r": 2, "b": 3, "n": 4}
CODE_TO_PROMO_CHAR = {v: k for k, v in PROMO_CHAR_TO_CODE.items()}


def uci_to_parts(uci: str) -> tuple[int, int, Optional[str]]:
    # uci like e2e4 or e7e8q
    uci = uci.strip()
    if len(uci) < 4:
        raise ValueError("Invalid UCI")
    from_sq = _algebraic_to_square(uci[0:2])
    to_sq = _algebraic_to_square(uci[2:4])
    promo = None
    if len(uci) > 4:
        promo = uci[4].lower()
    return from_sq, to_sq, promo


def _algebraic_to_square(s: str) -> int:
    file = ord(s[0]) - ord("a")
    rank = int(s[1]) - 1
    return rank * 8 + file


def _square_to_algebraic(sq: int) -> str:
    file = sq % 8
    rank = sq // 8
    return f"{chr(ord('a') + file)}{rank + 1}"


def move_to_index(move) -> int:
    """Accepts either a UCI string or a Move-like object with attributes
    from_square, to_square, and optional promotion (either int/const or char).
    """
    # if string, parse
    if isinstance(move, str):
        from_sq, to_sq, promo = uci_to_parts(move)
        promo_code = PROMO_CHAR_TO_CODE.get(promo, 0)
    else:
        # object with attributes
        from_sq = getattr(move, "from_square")
        to_sq = getattr(move, "to_square")
        promo = getattr(move, "promotion", None)
        # promotion may be encoded as int/string; normalize
        if promo is None:
            promo_code = 0
        elif isinstance(promo, str):
            promo_code = PROMO_CHAR_TO_CODE.get(promo.lower(), 0)
        else:
            # likely python-chess constant like chess.QUEEN; map by name if possible
            try:
                name = promo.name.lower()
                promo_code = PROMO_CHAR_TO_CODE.get(name[0], 0)
            except Exception:
                promo_code = 0
    return int(from_sq * (NUM_TO * NUM_PROMO) + to_sq * NUM_PROMO + promo_code)


def index_to_move(index: int, board) -> Optional[str]:
    """Convert an index back to a UCI move string; returns None if the move is illegal
    in the provided board. `board` may be the package Board wrapper or a python-chess
    Board; to check legality we compare generated UCI against available legal moves.
    """
    if index < 0 or index >= POLICY_SIZE:
        return None
    from_sq = index // (NUM_TO * NUM_PROMO)
    rem = index % (NUM_TO * NUM_PROMO)
    to_sq = rem // NUM_PROMO
    promo = rem % NUM_PROMO
    promo_char = CODE_TO_PROMO_CHAR.get(promo, None)
    uci = _square_to_algebraic(from_sq) + _square_to_algebraic(to_sq)
    if promo_char:
        uci += promo_char
    # check legality: board.legal_moves may yield strings or Move objects
    legal = board.legal_moves()
    # normalize legal moves to UCI strings
    legal_ucis = []
    for m in legal:
        if isinstance(m, str):
            legal_ucis.append(m)
        else:
            # assume Move-like with uci() method
            try:
                legal_ucis.append(m.uci())
            except Exception:
                # fallback: build UCI from attributes
                try:
                    u = _square_to_algebraic(m.from_square) + _square_to_algebraic(m.to_square)
                    if getattr(m, "promotion", None):
                        pm = getattr(m, "promotion")
                        if isinstance(pm, str):
                            u += pm
                    legal_ucis.append(u)
                except Exception:
                    continue
    if uci in legal_ucis:
        return uci
    # try without promotion if promoted move illegal but non-promo move legal
    if promo_char:
        uci2 = _square_to_algebraic(from_sq) + _square_to_algebraic(to_sq)
        if uci2 in legal_ucis:
            return uci2
    return None


if __name__ == "__main__":
    # small smoke test
    u = "e2e4"
    idx = move_to_index(u)
    print(idx, index_to_move(idx, __import__("gambitnn").env.board.Board()))
