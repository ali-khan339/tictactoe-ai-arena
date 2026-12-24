"""Board: stores the 3x3 grid and knows the rules of the game."""
from .exceptions import InvalidMoveError

X = 1
O = -1  # noqa: E741
EMPTY = 0
SYMBOLS = {X: "X", O: "O", EMPTY: " "}


class Board:
    LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8),
             (0, 3, 6), (1, 4, 7), (2, 5, 8),
             (0, 4, 8), (2, 4, 6)]

    def __init__(self, cells=None):
        self.cells = list(cells) if cells is not None else [EMPTY] * 9

    def copy(self):
        return Board(self.cells)

    def key(self):
        """Hashable form of the board (used for caching and Q-table)."""
        return tuple(self.cells)

    def available_moves(self):
        return [i for i, c in enumerate(self.cells) if c == EMPTY]

    def make_move(self, position, mark):
        if not 0 <= position <= 8:
            raise InvalidMoveError("Position 0 se 8 ke darmiyan honi chahiye")
        if self.cells[position] != EMPTY:
            raise InvalidMoveError("Ye cell pehle se bhara hua hai")
        self.cells[position] = mark

    def undo_move(self, position):
        self.cells[position] = EMPTY

    def winner(self):
        """Return X, O or 0 (nobody has won yet)."""
        for a, b, c in self.LINES:
            if self.cells[a] != EMPTY and \
                    self.cells[a] == self.cells[b] == self.cells[c]:
                return self.cells[a]
        return 0

    def is_full(self):
        return EMPTY not in self.cells

    def is_over(self):
        return self.winner() != 0 or self.is_full()

    def next_turn(self):
        """X always starts, so count the marks to know who is next."""
        return X if self.cells.count(X) == self.cells.count(O) else O

    def display(self):
        """Empty cells show their number (1-9) to help the human player."""
        def cell(i):
            return SYMBOLS[self.cells[i]] if self.cells[i] else str(i + 1)
        rows = [f" {cell(r)} | {cell(r + 1)} | {cell(r + 2)} "
                for r in (0, 3, 6)]
        return "\n---+---+---\n".join(rows)

    def __str__(self):
        return self.display()
