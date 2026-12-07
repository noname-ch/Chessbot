"""The bot interface. Write your own bot by subclassing BaseBot (see bots/example_bot.py)."""
import chess


class BaseBot:
    """Base class for every chess bot in the lab - similar to RLBot's BaseAgent.

    Override `choose_move`. The board you get is a copy, so you can push/pop freely.
    Optionally set `self.last_info` to a dict (e.g. {"eval": 35, "depth": 3}) which the
    UI shows while you play against the bot.
    """

    name = "Unnamed bot"

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.last_info: dict | None = None

    def new_game(self, color: chess.Color) -> None:
        """Called once before the game starts with the color this bot plays."""

    def choose_move(self, board: chess.Board) -> chess.Move:
        raise NotImplementedError

    def close(self) -> None:
        """Release resources (engine processes, files...)."""
