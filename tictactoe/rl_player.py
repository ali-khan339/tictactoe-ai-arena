"""Reinforcement Learning player: Q-Learning trained by self-play."""
import pickle
import random

from .board import Board
from .players import Player


class QLearningPlayer(Player):
    def __init__(self, name="Q-Learning (RL)", seed=None):
        super().__init__(name)
        self._q = {}                         # (state, action) -> value
        self._rng = random.Random(seed)
        self.episodes_trained = 0

    # ---------- helpers ----------
    def _value(self, state, action):
        return self._q.get((state, action), 0.0)

    def _best_value(self, state, legal):
        return max(self._value(state, a) for a in legal)

    def _pick(self, state, legal, epsilon):
        if self._rng.random() < epsilon:
            return self._rng.choice(legal)          # explore
        top = self._best_value(state, legal)
        return self._rng.choice([a for a in legal
                                 if self._value(state, a) == top])  # exploit

    # ---------- play ----------
    def choose_move(self, board):
        state = tuple(c * self.mark for c in board.cells)
        return self._pick(state, board.available_moves(), epsilon=0.0)

    # ---------- training ----------
    def train(self, episodes=30000, alpha=0.3, gamma=0.9,
              eps_start=0.5, eps_end=0.05):
        """Self-play: the same Q-table plays both X and O."""
        for ep in range(episodes):
            epsilon = eps_start - (eps_start - eps_end) * ep / episodes
            board, history, turn = Board(), [], 1
            while not board.is_over():
                state = tuple(c * turn for c in board.cells)
                legal = board.available_moves()
                action = self._pick(state, legal, epsilon)
                history.append((state, action, legal, turn))
                board.make_move(action, turn)
                turn = -turn
            self._learn(history, board.winner(), alpha, gamma)
        self.episodes_trained += episodes

    def _learn(self, history, winner, alpha, gamma):
        n = len(history)
        for i in range(n - 1, -1, -1):
            state, action, _, mark = history[i]
            if i == n - 1:                          # last move of the game
                target = 1.0 if winner == mark else 0.5
            elif i == n - 2:                        # opponent ended the game
                target = -1.0 if winner != 0 else 0.5
            else:                                   # look at my next turn
                nxt_state, _, nxt_legal, _ = history[i + 2]
                target = gamma * self._best_value(nxt_state, nxt_legal)
            old = self._value(state, action)
            self._q[(state, action)] = old + alpha * (target - old)

    # ---------- save / load ----------
    def save(self, path="saved_models/q_table.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self._q, f)

    def load(self, path="saved_models/q_table.pkl"):
        with open(path, "rb") as f:
            self._q = pickle.load(f)
