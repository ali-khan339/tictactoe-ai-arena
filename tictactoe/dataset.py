"""Creates a training dataset: board state -> best move (using Minimax)."""
import pandas as pd

from .board import Board, O, X
from .players import MinimaxPlayer

COLUMNS = [f"c{i}" for i in range(9)]


class DatasetGenerator:
    def __init__(self):
        self._teacher = {X: MinimaxPlayer(), O: MinimaxPlayer()}
        self._teacher[X].mark = X
        self._teacher[O].mark = O

    def _reachable_states(self):
        """Every board that can appear in a real game (X starts)."""
        seen = set()
        stack = [Board()]
        while stack:
            board = stack.pop()
            if board.key() in seen:
                continue
            seen.add(board.key())
            if board.is_over():
                continue
            turn = board.next_turn()
            for move in board.available_moves():
                child = board.copy()
                child.make_move(move, turn)
                stack.append(child)
        return [Board(k) for k in seen if not Board(k).is_over()]

    def generate(self):
        """Return DataFrame. Board is seen from the mover's point of view
        (1 = my mark, -1 = opponent) so one model plays both X and O."""
        rows = {}
        for board in self._reachable_states():
            turn = board.next_turn()
            best = min(self._teacher[turn].best_moves(board))
            features = tuple(c * turn for c in board.cells)
            rows[features] = best
        data = [list(f) + [m] for f, m in rows.items()]
        return pd.DataFrame(data, columns=COLUMNS + ["best_move"])

    def generate_csv(self, path="data/tictactoe_dataset.csv"):
        df = self.generate()
        df.to_csv(path, index=False)
        return df
