"""Play GUI (Tkinter) for GambitNN.

This script replaces the previous pygame-based player and provides the same
command-line interface. Use `--color` to select the AI color and `--model` to
load an optional model checkpoint.
"""

from __future__ import annotations

import sys
from pathlib import Path
# Insert repository root (parent of scripts/) to sys.path if not already present.
_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import argparse
import threading
import tkinter as tk

import torch

try:
    import chess
except Exception:
    chess = None

from gambitnn.env.board import Board
from gambitnn.mcts.puct_mcts import PUCT
from gambitnn.net.model import PolicyValueNet

SQUARE = 64
BOARD_PIXELS = SQUARE * 8
WHITE = "#f0d9b5"
BROWN = "#b58863"
PIECE_FONT = ("Helvetica", 24, "bold")

PIECE_SYMBOLS = {
    "p": "♟",
    "r": "♜",
    "n": "♞",
    "b": "♝",
    "q": "♛",
    "k": "♚",
    "P": "♙",
    "R": "♖",
    "N": "♘",
    "B": "♗",
    "Q": "♕",
    "K": "♔",
}


class AIThread(threading.Thread):
    def __init__(self, color: str = "black", model_path: Path | None = None):
        super().__init__(daemon=True)
        self.model = PolicyValueNet()
        # try to load provided model
        if model_path is not None:
            try:
                sd = torch.load(model_path, map_location="cpu")
                if isinstance(sd, dict) and any(k.startswith("conv1") for k in sd.keys()):
                    self.model.load_state_dict(sd)
                elif isinstance(sd, PolicyValueNet):
                    self.model = sd
                else:
                    try:
                        self.model.load_state_dict(sd)
                    except Exception:
                        pass
            except Exception:
                pass
        self.puct = PUCT(self.model, c_puct=1.0)
        self.color = color
        self.request = threading.Event()
        self.move = None
        self.board = Board()
        self.running = True

    def run(self):
        while self.running:
            self.request.wait()
            self.request.clear()
            try:
                move, visits = self.puct.run(self.board, num_simulations=80)
                self.move = move
            except Exception:
                self.move = None

    def stop(self):
        self.running = False
        self.request.set()


class PlayGUI:
    def __init__(self, root, ai_color: str = "black", model_path: Path | None = None):
        self.root = root
        self.canvas = tk.Canvas(root, width=BOARD_PIXELS, height=BOARD_PIXELS)
        self.canvas.pack()
        self.selected = None
        self.ai_color = ai_color

        # underlying board uses wrapper which may be python-chess or fallback
        self.board = chess.Board() if chess else Board()
        self.ai = AIThread(color=ai_color, model_path=model_path)
        self.ai.board = Board.from_fen(self.board.fen())
        self.ai.start()

        self.canvas.bind("<Button-1>", self.on_click)
        self.draw_board()
        self.root.after(200, self.poll_ai)

    def poll_ai(self):
        # check if AI produced a move
        if self.ai.move is not None:
            try:
                mv = self.ai.move
                if chess and mv is not None:
                    m = chess.Move.from_uci(mv)
                    if m in self.board.legal_moves:
                        self.board.push(m)
                else:
                    if mv is not None:
                        self.board.push(mv)
                # sync ai board
                self.ai.board = Board.from_fen(self.board.fen())
            except Exception:
                pass
            self.ai.move = None
            self.draw_board()

        # if it's AI's turn, request a move
        if chess:
            if (self.board.turn == chess.WHITE and self.ai.color == "white") or (
                self.board.turn == chess.BLACK and self.ai.color == "black"
            ):
                self.ai.request.set()
        else:
            # fallback: request once after first human move if AI is black
            if not getattr(self.board, "_moves", None) and self.ai.color == "black":
                self.ai.request.set()

        self.root.after(200, self.poll_ai)

    def on_click(self, event):
        col = event.x // SQUARE
        row = event.y // SQUARE
        sq = (7 - row) * 8 + col
        if self.selected is None:
            self.selected = sq
            self.draw_board()
            return
        # build move
        if chess:
            move = chess.Move(from_square=self.selected, to_square=sq)
            if move in self.board.legal_moves:
                self.board.push(move)
                self.ai.board = Board.from_fen(self.board.fen())
        else:
            # using fallback; build UCI string
            uci = _square_to_algebraic(self.selected) + _square_to_algebraic(sq)
            try:
                self.board.push(uci)
                self.ai.board = Board.from_fen(self.board.fen())
            except Exception:
                pass
        self.selected = None
        self.draw_board()

    def draw_board(self):
        self.canvas.delete("all")
        for r in range(8):
            for c in range(8):
                color = WHITE if (r + c) % 2 == 0 else BROWN
                x = c * SQUARE
                y = r * SQUARE
                self.canvas.create_rectangle(x, y, x + SQUARE, y + SQUARE, fill=color, outline=color)
        # draw pieces
        if chess:
            piece_map = self.board.piece_map()
            for sq, piece in piece_map.items():
                row = 7 - (sq // 8)
                col = sq % 8
                symbol = PIECE_SYMBOLS.get(piece.symbol(), piece.symbol())
                x = col * SQUARE + SQUARE // 2
                y = row * SQUARE + SQUARE // 2
                self.canvas.create_text(x, y, text=symbol, font=PIECE_FONT)
        else:
            # fallback has no piece map; we can't show pieces
            pass

    def stop(self):
        self.ai.stop()


def _square_to_algebraic(sq: int) -> str:
    file = sq % 8
    rank = sq // 8
    return f"{chr(ord('a') + file)}{rank + 1}"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--color", choices=("white", "black"), default="black")
    parser.add_argument("--model", type=str, default=None, help="Optional path to a saved model (state_dict or full model)")
    args = parser.parse_args(argv)

    root = tk.Tk()
    root.title("GambitNN Play (Tk)")
    model_path = Path(args.model) if args.model else None
    gui = PlayGUI(root, ai_color=args.color, model_path=model_path)

    def on_close():
        gui.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()

