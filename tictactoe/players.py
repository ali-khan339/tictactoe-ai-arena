"""Player hierarchy: abstract Player + Human, Random and Minimax players."""
import random
from abc import ABC, abstractmethod

from .exceptions import InvalidMoveError


class Player(ABC):
    """Every player has a name, a mark (set by Game) and choose_move()."""

    def __init__(self, name):
        self.name = name
        self.mark = None

    @abstractmethod
    def choose_move(self, board):
        """Return a position 0-8 for the given board."""

    def __str__(self):
        return self.name


class HumanPlayer(Player):
    def __init__(self, name="You", input_fn=input):
        super().__init__(name)
        self._input = input_fn

    def choose_move(self, board):
        while True:
            text = self._input(f"{self.name}, apni move chunein (1-9): ")
            try:
                position = int(text) - 1
                if position not in board.available_moves():
                    raise InvalidMoveError("Ye cell available nahi")
                return position
            except ValueError:
                print("Sirf 1 se 9 ke darmiyan number likhein.")
            except InvalidMoveError as err:
                print(err)


class RandomPlayer(Player):
    """Easy level: plays any legal move."""

    def __init__(self, name="Random (Easy)", seed=None):
        super().__init__(name)
        self._rng = random.Random(seed)

    def choose_move(self, board):
        return self._rng.choice(board.available_moves())


class MinimaxPlayer(Player):
    """Hard level: Minimax with Alpha-Beta pruning (never loses)."""

    def __init__(self, name="Minimax (Hard)", seed=None):
        super().__init__(name)
        self._rng = random.Random(seed)
        self._cache = {}          # board state -> {move: score}

    def move_scores(self, board):
        key = (board.key(), self.mark)
        if key in self._cache:
            return self._cache[key]
        work = board.copy()
        scores = {}
        for move in work.available_moves():
            work.make_move(move, self.mark)
            scores[move] = self._alphabeta(work, -self.mark, 1,
                                           float("-inf"), float("inf"))
            work.undo_move(move)
        self._cache[key] = scores
        return scores

    def best_moves(self, board):
        scores = self.move_scores(board)
        top = max(scores.values())
        return [m for m, s in scores.items() if s == top]

    def choose_move(self, board):
        return self._rng.choice(self.best_moves(board))

    def _alphabeta(self, board, turn, depth, alpha, beta):
        winner = board.winner()
        if winner == self.mark:
            return 10 - depth          # faster win is better
        if winner == -self.mark:
            return depth - 10          # slower loss is better
        if board.is_full():
            return 0

        if turn == self.mark:          # maximizing
            best = float("-inf")
            for move in board.available_moves():
                board.make_move(move, turn)
                best = max(best, self._alphabeta(board, -turn, depth + 1,
                                                 alpha, beta))
                board.undo_move(move)
                alpha = max(alpha, best)
                if beta <= alpha:
                    break              # pruning
            return best

        best = float("inf")            # minimizing
        for move in board.available_moves():
            board.make_move(move, turn)
            best = min(best, self._alphabeta(board, -turn, depth + 1,
                                             alpha, beta))
            board.undo_move(move)
            beta = min(beta, best)
            if beta <= alpha:
                break
        return best
