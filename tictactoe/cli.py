"""Console menu for the Tic-Tac-Toe AI Arena."""
import os

from .arena import Arena
from .dataset import DatasetGenerator
from .exceptions import GameError
from .game import Game
from .ml_player import MLModel, MLPlayer
from .players import HumanPlayer, MinimaxPlayer, RandomPlayer
from .rl_player import QLearningPlayer
from .stats import StatsTracker

ML_PATH = "saved_models/ml_model.pkl"
RL_PATH = "saved_models/q_table.pkl"
DATA_PATH = "data/tictactoe_dataset.csv"
HISTORY_PATH = "data/game_history.csv"

MENU = """
===== TIC-TAC-TOE AI ARENA =====
1. Human vs Computer
2. Human vs Human
3. AI vs AI (ek game dekho)
4. AI Tournament (statistics + chart)
5. ML model train karo
6. RL agent train karo
7. Meri game history dekho
0. Exit
"""

DIFFICULTIES = {
    "1": "Easy   - Random",
    "2": "Medium - Machine Learning",
    "3": "Hard   - Minimax (Alpha-Beta)",
    "4": "Expert - Q-Learning (RL)",
}


class ConsoleMenu:
    def __init__(self):
        os.makedirs("data", exist_ok=True)
        os.makedirs("saved_models", exist_ok=True)
        self._ml_model = None
        self._rl_player = None
        self._actions = {
            "1": self.human_vs_computer, "2": self.human_vs_human,
            "3": self.watch_ai_game, "4": self.tournament,
            "5": self.train_ml, "6": self.train_rl, "7": self.show_history,
        }

    # ---------- AI builders (load, or train if missing) ----------
    def _get_ml_model(self):
        if self._ml_model is None:
            model = MLModel()
            if os.path.exists(ML_PATH):
                model.load(ML_PATH)
            else:
                print("ML model nahi mila. Train ho raha hai...")
                model.train(DatasetGenerator().generate_csv(DATA_PATH))
                model.save(ML_PATH)
            self._ml_model = model
        return self._ml_model

    def _get_rl_player(self):
        if self._rl_player is None:
            player = QLearningPlayer()
            if os.path.exists(RL_PATH):
                player.load(RL_PATH)
            else:
                print("RL agent nahi mila. Self-play se train ho raha hai...")
                player.train(50000)
                player.save(RL_PATH)
            self._rl_player = player
        return self._rl_player

    def _make_computer(self, level):
        if level == "1":
            return RandomPlayer()
        if level == "2":
            return MLPlayer(self._get_ml_model())
        if level == "3":
            return MinimaxPlayer()
        return self._get_rl_player()

    # ---------- helpers ----------
    @staticmethod
    def _choose(prompt, valid):
        while True:
            value = input(prompt).strip()
            if value.lower() in valid:
                return value.lower()
            print("Ghalat input, dobara koshish karein.")

    def _play_and_save(self, player_x, player_o, label):
        result = Game(player_x, player_o, verbose=True).play()
        print("\nResult:", "Draw!" if result.winner == 0
              else f"{result.winner_name} won!")
        tracker = StatsTracker()
        tracker.record(player_x, player_o, result, label)
        tracker.save_csv(HISTORY_PATH)

    # ---------- actions ----------
    def human_vs_computer(self):
        print("\nSelect Hard Level:")
        for key, text in DIFFICULTIES.items():
            print(f"  {key}. {text}")
        level = self._choose("Level (1-4): ", DIFFICULTIES)
        side = self._choose("You X (First Turn) or O? ", ("x", "o"))
        computer = self._make_computer(level)
        human = HumanPlayer("You")
        if side == "x":
            self._play_and_save(human, computer, f"You vs {computer.name}")
        else:
            self._play_and_save(computer, human, f"{computer.name} vs You")

    def human_vs_human(self):
        p1 = HumanPlayer(input("Player 1 (X) name: ").strip() or "Player1")
        p2 = HumanPlayer(input("Player 2 (O) name: ").strip() or "Player2")
        self._play_and_save(p1, p2, f"{p1.name} vs {p2.name}")

    def watch_ai_game(self):
        x = MinimaxPlayer()
        o = MLPlayer(self._get_ml_model())
        result = Game(x, o, verbose=True).play()
        print("\nNatija:", result.winner_name)

    def tournament(self):
        games = int(input("How many games in each round (e.g. 100): ") or 100)
        players = [RandomPlayer(), MLPlayer(self._get_ml_model()),
                   self._get_rl_player(), MinimaxPlayer()]
        arena = Arena(players, games_per_match=games)
        tracker = arena.run()
        print("\n--- Result of Rounds ---")
        print(tracker.matchup_table().to_string(index=False))
        print("\n--- Leaderboard ---")
        print(tracker.summary().to_string(index=False))
        tracker.save_csv("data/tournament_history.csv")
        print("\nChart saved:", arena.plot())

    def train_ml(self):
        print("Dataset is load (Minimax labels)...")
        df = DatasetGenerator().generate_csv(DATA_PATH)
        print(f"Dataset: {len(df)} board states -> {DATA_PATH}")
        model = MLModel()
        accuracy = model.train(df)
        model.save(ML_PATH)
        self._ml_model = model
        print(f"Model train successfully. Test accuracy: {accuracy * 100:.1f}%")

    def train_rl(self):
        episodes = int(input("How many episodes (e.g. 50000): ") or 50000)
        player = QLearningPlayer()
        player.train(episodes)
        player.save(RL_PATH)
        self._rl_player = player
        print(f"RL agent {episodes} games learn successfully and save.")

    def show_history(self):
        tracker = StatsTracker.load_csv(HISTORY_PATH)
        if tracker.to_dataframe().empty:
            print("Abhi tak koi game record nahi hui.")
            return
        print(tracker.summary().to_string(index=False))

    # ---------- main loop ----------
    def run(self):
        while True:
            print(MENU)
            choice = input("Select option: ").strip()
            if choice == "0":
                print("Allah Hafiz!")
                break
            action = self._actions.get(choice)
            if action is None:
                print("Wrong option.")
                continue
            try:
                action()
            except GameError as err:
                print(f"Error: {err}")
            except ValueError:
                print("Wrong input: Enter number.")
