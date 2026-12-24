"""StatsTracker: stores game results in a Pandas DataFrame / CSV file."""
import os
from datetime import datetime

import pandas as pd

COLUMNS = ["time", "matchup", "player_x", "player_o", "winner", "moves"]


class StatsTracker:
    def __init__(self):
        self._rows = []

    def record(self, player_x, player_o, result, matchup=None):
        self._rows.append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "matchup": matchup or f"{player_x.name} vs {player_o.name}",
            "player_x": player_x.name,
            "player_o": player_o.name,
            "winner": result.winner_name,
            "moves": len(result.moves),
        })

    def to_dataframe(self):
        return pd.DataFrame(self._rows, columns=COLUMNS)

    def summary(self):
        """Wins / draws / losses for every player."""
        df = self.to_dataframe()
        if df.empty:
            return pd.DataFrame(columns=["player", "games", "wins",
                                         "draws", "losses", "win_rate_%"])
        names = set(df["player_x"]) | set(df["player_o"])
        rows = []
        for name in sorted(names):
            played = df[(df["player_x"] == name) | (df["player_o"] == name)]
            wins = int((played["winner"] == name).sum())
            draws = int((played["winner"] == "Draw").sum())
            games = len(played)
            rows.append({"player": name, "games": games, "wins": wins,
                         "draws": draws, "losses": games - wins - draws,
                         "win_rate_%": round(100 * wins / games, 1)})
        return pd.DataFrame(rows).sort_values("wins", ascending=False)

    def matchup_table(self):
        """For each matchup: wins of first player, draws, wins of second."""
        df = self.to_dataframe()
        rows = []
        for matchup, group in df.groupby("matchup", sort=False):
            first, second = matchup.split(" vs ")
            winners = group["winner"]
            rows.append({"matchup": matchup,
                         "first_wins": int((winners == first).sum()),
                         "draws": int((winners == "Draw").sum()),
                         "second_wins": int((winners == second).sum())})
        return pd.DataFrame(rows)

    def save_csv(self, path="data/game_history.csv"):
        new = self.to_dataframe()
        if os.path.exists(path):
            new = pd.concat([pd.read_csv(path), new], ignore_index=True)
        new.to_csv(path, index=False)

    @staticmethod
    def load_csv(path="data/game_history.csv"):
        tracker = StatsTracker()
        if os.path.exists(path):
            tracker._rows = pd.read_csv(path).to_dict("records")
        return tracker
