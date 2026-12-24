"""Custom exceptions for the Tic-Tac-Toe AI Arena."""


class GameError(Exception):
    """Base class for all game errors."""


class InvalidMoveError(GameError):
    """Raised when a move is outside the board or the cell is taken."""


class ModelNotTrainedError(GameError):
    """Raised when an AI model is used before training/loading."""
