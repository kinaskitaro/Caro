import time

import caro
from caro import DQNBot, GomokuGame


def _make_bot():
    """Create a DQNBot without loading the (large) model.

    The functions under test (``evaluate_position``, ``tactical_move``) do not
    use ``self.model``, so the model is not required and loading it would only
    slow the suite. ``cfg`` is set to the "medium" config so the threat-search
    steps of ``tactical_move`` are exercised.
    """
    bot = DQNBot.__new__(DQNBot)
    bot.cfg = caro.LEVEL_CONFIG["medium"]
    return bot


def _make_board(n_human=15, n_bot=15):
    """Build a fixed mid-game board with no 5-in-a-row (deterministic)."""
    game = GomokuGame()
    human = [
        (0, 0), (0, 2), (1, 1), (1, 3), (2, 0), (2, 2), (3, 1), (3, 3),
        (4, 0), (4, 2), (5, 1), (5, 3), (6, 6), (6, 8), (7, 7),
        (7, 9), (8, 8), (8, 10), (9, 9), (9, 11),
    ]
    bot = [
        (0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 0), (3, 2), (4, 1),
        (4, 3), (5, 0), (5, 2), (6, 7), (6, 9), (7, 8), (7, 10),
        (8, 7), (8, 9), (9, 8), (9, 10), (10, 10),
    ]
    for r, c in human[:n_human]:
        game.board[r, c] = 1
    for r, c in bot[:n_bot]:
        game.board[r, c] = -1
    return game


def test_evaluate_position_time():
    """evaluate_position must be fast enough for search (200 calls < 0.5s)."""
    bot = _make_bot()
    game = _make_board()
    start = time.perf_counter()
    for _ in range(200):
        bot.evaluate_position(game, 1)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5, f"evaluate_position too slow: {elapsed:.3f}s for 200 calls"


def test_tactical_move_time():
    """tactical_move must be fast enough for the UI (200 calls < 1.0s)."""
    bot = _make_bot()
    game = _make_board()
    candidates = game.candidate_actions(radius=4)
    start = time.perf_counter()
    for _ in range(200):
        bot.tactical_move(game, -1, candidates)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"tactical_move too slow: {elapsed:.3f}s for 200 calls"
