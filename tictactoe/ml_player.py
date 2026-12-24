"""Machine Learning player: a classifier that predicts the best move."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from .dataset import COLUMNS
from .exceptions import ModelNotTrainedError
from .players import Player


class MLModel:
    """Wraps scikit-learn model (training, saving, loading)."""

    def __init__(self):
        self._model = RandomForestClassifier(n_estimators=100,
                                             random_state=42)
        self._trained = False
        self.accuracy = None

    def train(self, df, test_size=0.2, sample_fraction=1.0):
        if sample_fraction < 1.0:
            df = df.sample(frac=sample_fraction, random_state=42)
        x = df[COLUMNS]
        y = df["best_move"]
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=test_size, random_state=42)
        self._model.fit(x_train, y_train)
        self.accuracy = round(self._model.score(x_test, y_test), 3)
        self._trained = True
        return self.accuracy

    def predict_proba(self, features):
        if not self._trained:
            raise ModelNotTrainedError("ML model abhi train nahi hua")
        frame = pd.DataFrame([features], columns=COLUMNS)
        return dict(zip(self._model.classes_,
                        self._model.predict_proba(frame)[0]))

    def save(self, path="saved_models/ml_model.pkl"):
        joblib.dump(self._model, path)

    def load(self, path="saved_models/ml_model.pkl"):
        self._model = joblib.load(path)
        self._trained = True


class MLPlayer(Player):
    """Picks the legal move with the highest predicted probability."""

    def __init__(self, model, name="ML Player (Medium)"):
        super().__init__(name)
        self._model = model

    def choose_move(self, board):
        features = [c * self.mark for c in board.cells]
        proba = self._model.predict_proba(features)
        legal = board.available_moves()
        return max(legal, key=lambda m: proba.get(m, 0.0))
