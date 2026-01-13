"""PUCT MCTS implementation that uses a PolicyValue network for priors and values.

This implementation is single-threaded and intended for correctness and testing
in the repository skeleton. It supports:
- selection using PUCT
- expansion with network priors
- backup of values
- returning visit counts for policy targets

Note: This is a compact, educative implementation and omits some AlphaZero
optimizations (virtual loss, parallelization, transposition tables) for now.
"""

from __future__ import annotations

import math
import numpy as np
from typing import Dict, Tuple, Optional

import torch

from gambitnn.net.move_encoding import move_to_index, index_to_move, POLICY_SIZE
from gambitnn.net.model import PolicyValueNet
from gambitnn.env.board import Board


class Node:
    __slots__ = ("visit_count", "to_play", "total_value", "prior", "children")

    def __init__(self, prior: float = 0.0, to_play: int = 1):
        self.visit_count = 0
        self.to_play = to_play
        self.total_value = 0.0
        self.prior = prior
        self.children: Dict[int, Node] = {}

    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count


class PUCT:
    def __init__(self, net: PolicyValueNet, c_puct: float = 1.0):
        self.net = net
        self.c_puct = c_puct

    def run(self, board, num_simulations: int = 50) -> Tuple[str, np.ndarray]:
        root = Node()
        # expand root with network priors
        policy_logits, value = self._evaluate(board)
        priors = self._policy_from_logits(policy_logits, board)
        for idx, p in priors.items():
            root.children[idx] = Node(prior=p, to_play=getattr(board, 'turn', True))

        for _ in range(num_simulations):
            self._simulate(board, root)

        # choose best move by visit count
        legal = list(board.legal_moves())
        counts = np.zeros(len(legal), dtype=np.float32)
        for i, m in enumerate(legal):
            idx = move_to_index(m)
            node = root.children.get(idx)
            counts[i] = node.visit_count if node else 0.0

        best_idx = int(np.argmax(counts))
        # best move as UCI string
        best_move = legal[best_idx]
        if not isinstance(best_move, str):
            try:
                best_move = best_move.uci()
            except Exception:
                # try to build UCI
                best_move = f"{best_move.from_square}{best_move.to_square}"
        return best_move, counts

    def _simulate(self, board, root: Node):
        path = []
        node = root
        # make a copy of board; Board wrapper has copy(), python-chess has copy()
        sim_board = board.copy()

        # selection
        while True:
            if not node.children:
                break
            # select child with max UCB
            best_score = -float("inf")
            best_action = None
            total_visits = sum(c.visit_count for c in node.children.values())
            for a, child in node.children.items():
                q = child.q_value()
                u = self.c_puct * child.prior * math.sqrt(total_visits) / (1 + child.visit_count)
                score = q + u
                if score > best_score:
                    best_score = score
                    best_action = a
            if best_action is None:
                break
            mv_uci = index_to_move(best_action, sim_board)
            if mv_uci is None:
                # illegal from current position; prune
                break
            # try to push move (accept both UCI string and Move objects)
            try:
                sim_board.push(mv_uci)
            except Exception:
                try:
                    import chess as _chess

                    sim_board.push(_chess.Move.from_uci(mv_uci))
                except Exception:
                    # cannot push, break
                    break
            path.append((node, best_action))
            node = node.children.get(best_action, node)

            if sim_board.is_game_over():
                break

        # expansion
        if not sim_board.is_game_over():
            policy_logits, value = self._evaluate(sim_board)
            priors = self._policy_from_logits(policy_logits, sim_board)
            for idx, p in priors.items():
                if idx not in node.children:
                    node.children[idx] = Node(prior=p, to_play=getattr(sim_board, 'turn', True))
        else:
            # terminal value
            try:
                result = sim_board.result()
            except Exception:
                result = 0
            value = float(result)

        # backup
        self._backup(path, value)

    def _backup(self, path, value: float):
        # value is from the perspective of the player to move at leaf
        for node, action in reversed(path):
            node.visit_count += 1
            node.total_value += value
            # flip value for the opponent
            value = -value

    def _evaluate(self, board) -> Tuple[torch.Tensor, float]:
        # convert board to tensor expected by net
        x = board_to_tensor(board)
        with torch.no_grad():
            logits, value = self.net(x)
            logits = logits.squeeze(0).cpu().numpy()
            value = float(value.item())
        return logits, value

    def _policy_from_logits(self, logits: np.ndarray, board) -> Dict[int, float]:
        # convert logits to a sparse dict over legal moves' indices
        probs = np.exp(logits - np.max(logits))
        probs = probs / (probs.sum() + 1e-8)
        priors = {}
        for m in board.legal_moves():
            idx = move_to_index(m)
            priors[idx] = float(probs[idx]) if idx < len(probs) else 0.0
        # renormalize over legal moves
        s = sum(priors.values())
        if s > 0:
            for k in priors:
                priors[k] /= s
        else:
            # fallback uniform
            n = len(priors) or 1
            for k in priors:
                priors[k] = 1.0 / n
        return priors


def board_to_tensor(board):
    # Convert board to the same plane tensor used by env.Board.to_tensor
    import numpy as np
    from gambitnn.env.board import Board as BoardWrapper

    b = BoardWrapper.from_fen(board.fen())
    arr = b.to_tensor()
    # make batch dim
    return torch.from_numpy(arr).float().unsqueeze(0)
