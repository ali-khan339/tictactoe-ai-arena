"""Game: runs one match between two players."""
from dataclasses import dataclass, field

from .board import Board, O, X


@dataclass
class GameResult:
    winner: int                      # X, O or 0 for draw
    winner_name: str                 # player name or "Draw"
    moves: list = field(default_factory=list)


class Game:
    def __init__(self, player_x, player_o, verbose=False):
        self.player_x = player_x
        self.player_o = player_o
        self.player_x.mark = X
        self.player_o.mark = O
        self.verbose = verbose
        self.board = Board()

    def play(self):
        moves = []
        current = self.player_x
        while not self.board.is_over():
            if self.verbose:
                print("\n" + self.board.display())
            move = current.choose_move(self.board)
            self.board.make_move(move, current.mark)
            moves.append(move)
            current = self.player_o if current is self.player_x \
                else self.player_x
        if self.verbose:
            print("\n" + self.board.display())

        winner = self.board.winner()
        if winner == X:
            name = self.player_x.name
        elif winner == O:
            name = self.player_o.name
        else:
            name = "Draw"
        return GameResult(winner, name, moves)
