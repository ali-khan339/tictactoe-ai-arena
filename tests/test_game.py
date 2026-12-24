import unittest

from tictactoe.board import Board, O, X
from tictactoe.dataset import DatasetGenerator
from tictactoe.exceptions import InvalidMoveError
from tictactoe.game import Game
from tictactoe.ml_player import MLModel, MLPlayer
from tictactoe.players import HumanPlayer, MinimaxPlayer, RandomPlayer
from tictactoe.rl_player import QLearningPlayer
from tictactoe.stats import StatsTracker


class TestBoard(unittest.TestCase):
    def test_row_win(self):
        board = Board([X, X, X, 0, O, O, 0, 0, 0])
        self.assertEqual(board.winner(), X)

    def test_diagonal_win(self):
        board = Board([O, X, X, 0, O, 0, X, 0, O])
        self.assertEqual(board.winner(), O)

    def test_draw(self):
        board = Board([X, O, X, X, O, O, O, X, X])
        self.assertTrue(board.is_over())
        self.assertEqual(board.winner(), 0)

    def test_occupied_cell_rejected(self):
        board = Board()
        board.make_move(4, X)
        with self.assertRaises(InvalidMoveError):
            board.make_move(4, O)

    def test_out_of_range_rejected(self):
        with self.assertRaises(InvalidMoveError):
            Board().make_move(9, X)


class TestPlayers(unittest.TestCase):
    def test_minimax_blocks_win(self):
        # O threatens 0-1-2; X (minimax) must block position 2
        board = Board([O, O, 0, 0, X, 0, 0, 0, 0])
        player = MinimaxPlayer()
        player.mark = X
        self.assertEqual(player.choose_move(board), 2)

    def test_minimax_takes_win(self):
        board = Board([X, X, 0, O, O, 0, 0, 0, 0])
        player = MinimaxPlayer()
        player.mark = X
        self.assertEqual(player.choose_move(board), 2)

    def test_minimax_never_loses_to_random(self):
        for i in range(30):
            x, o = (MinimaxPlayer(), RandomPlayer(seed=i))
            if i % 2:
                x, o = o, x
            result = Game(x, o).play()
            self.assertNotEqual(result.winner_name, "Random (Easy)")

    def test_minimax_vs_minimax_is_draw(self):
        result = Game(MinimaxPlayer(seed=1), MinimaxPlayer(seed=2)).play()
        self.assertEqual(result.winner, 0)

    def test_human_retries_after_bad_input(self):
        answers = iter(["abc", "99", "5"])
        human = HumanPlayer("T", input_fn=lambda _: next(answers))
        self.assertEqual(human.choose_move(Board()), 4)


class TestAIPlayers(unittest.TestCase):
    def test_rl_trains_and_plays_legal_moves(self):
        agent = QLearningPlayer(seed=1)
        agent.train(500)
        agent.mark = X
        board = Board([X, O, 0, 0, 0, 0, 0, 0, 0])
        self.assertIn(agent.choose_move(board), board.available_moves())

    def test_ml_model_accuracy_and_legal_move(self):
        df = DatasetGenerator().generate()
        model = MLModel()
        accuracy = model.train(df)
        self.assertGreater(accuracy, 0.6)
        player = MLPlayer(model)
        player.mark = X
        board = Board([X, O, 0, 0, 0, 0, 0, 0, 0])
        self.assertIn(player.choose_move(board), board.available_moves())


class TestStats(unittest.TestCase):
    def test_stats_summary(self):
        a, b = RandomPlayer("A", seed=1), RandomPlayer("B", seed=2)
        tracker = StatsTracker()
        for _ in range(10):
            tracker.record(a, b, Game(a, b).play())
        summary = tracker.summary()
        self.assertEqual(int(summary["games"].iloc[0]), 10)


if __name__ == "__main__":
    unittest.main()
