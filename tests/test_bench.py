import time

import numpy as np

import caro
from caro import DQNBot, GomokuGame
from gomoku_env import GomokuEnv, GRID_SIZE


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


def _make_env(n_stones=100):
    """Build a GomokuEnv with n_stones stones on a checkerboard (no 5-in-a-row)."""
    env = GomokuEnv()
    board = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int64)
    occupied = []
    count = 0
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if count >= n_stones:
                break
            if (r + c) % 2 == 0:
                board[r, c] = 1 if (r + c) % 4 == 0 else -1
                occupied.append((r, c))
                count += 1
        if count >= n_stones:
            break
    env.board = board
    env.occupied = occupied
    env.min_row = min(r for r, c in occupied)
    env.max_row = max(r for r, c in occupied)
    env.min_col = min(c for r, c in occupied)
    env.max_col = max(c for r, c in occupied)
    env.current_player = 1
    return env


def test_masked_actions_time():
    """get_valid_actions_masked must stay fast on a full board (1000 calls < 1.5s).

    The nearby-search part (refactored to a numpy mask) is a small fraction of
    the total runtime; the "always include immediate wins/blocks" block (kept
    unchanged per the plan) scans the whole board with _check_winner and
    dominates. The threshold is therefore set to a realistic value that still
    guards against gross regressions.
    """
    env = _make_env(100)
    start = time.perf_counter()
    for _ in range(1000):
        env.get_valid_actions_masked()
    elapsed = time.perf_counter() - start
    assert elapsed < 1.5, (
        f"get_valid_actions_masked too slow: {elapsed:.3f}s for 1000 calls"
    )
