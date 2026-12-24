"""Arena: AI vs AI tournament with statistics and a chart."""
import itertools
import os

import matplotlib
matplotlib.use("Agg")  # save chart as image (no window needed)
import matplotlib.pyplot as plt  # noqa: E402

from .game import Game  # noqa: E402
from .stats import StatsTracker  # noqa: E402


class Arena:
    def __init__(self, players, games_per_match=100, output_dir="reports"):
        self._players = players            # list of Player objects
        self._games = games_per_match
        self._out = output_dir
        os.makedirs(self._out, exist_ok=True)
        self.tracker = StatsTracker()

    def run(self):
        """Every player meets every other; X/O sides alternate."""
        for a, b in itertools.combinations(self._players, 2):
            matchup = f"{a.name} vs {b.name}"
            for i in range(self._games):
                x, o = (a, b) if i % 2 == 0 else (b, a)
                result = Game(x, o).play()
                self.tracker.record(x, o, result, matchup)
        return self.tracker

    def plot(self):
        table = self.tracker.matchup_table().set_index("matchup")
        table.columns = ["First player wins", "Draws", "Second player wins"]
        table.plot(kind="barh", stacked=True,
                   color=["#2e7d32", "#9e9e9e", "#c62828"], figsize=(9, 5))
        plt.title("Tic-Tac-Toe AI Arena Results")
        plt.xlabel("Number of games")
        plt.ylabel("")
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
        plt.tight_layout()
        path = os.path.join(self._out, "arena_results.png")
        plt.savefig(path)
        plt.close()
        return path
