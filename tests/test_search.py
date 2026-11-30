import caro
from caro import DQNBot, GomokuGame, GRID_SIZE


def _make_bot():
    """Create a DQNBot without loading the (large) model.

    ``evaluate_position`` and ``tactical_move`` never touch ``self.model``,
    so the model is not required. ``cfg`` is set to the "medium" config so the
    threat-search steps of ``tactical_move`` are exercised. Loading a
    multi-hundred-MB model just to test it would slow the suite.
    """
    bot = DQNBot.__new__(DQNBot)
    bot.cfg = caro.LEVEL_CONFIG["medium"]
    return bot


def _make_board():
    """Build a fixed mid-game board with 40 stones (deterministic)."""
    game = GomokuGame()
    human = [
        (0, 0), (0, 2), (1, 1), (1, 3), (2, 0), (2, 2), (3, 1), (3, 3),
        (4, 0), (4, 2), (5, 1), (5, 3), (7, 7), (7, 9), (8, 8), (8, 10),
        (10, 10), (10, 12), (12, 11), (12, 13),
    ]
    bot = [
        (0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 0), (3, 2), (4, 1),
        (4, 3), (6, 6), (6, 8), (7, 8), (7, 10), (8, 7), (8, 9), (9, 9),
        (9, 11), (11, 10), (11, 12), (13, 12),
    ]
    for r, c in human:
        game.board[r, c] = 1
    for r, c in bot:
        game.board[r, c] = -1
    return game


def _expected_lines():
    """The set of every line of length >= 5 in all 4 directions.

    This is the source of truth for which lines ``evaluate_position`` must
    score. It is derived directly from board geometry, independent of the
    implementation.
    """
    expected = set()
    # Rows
    for r in range(GRID_SIZE):
        expected.add(frozenset((r, c) for c in range(GRID_SIZE)))
    # Columns
    for c in range(GRID_SIZE):
        expected.add(frozenset((r, c) for r in range(GRID_SIZE)))
    # Main diagonals (top-left to bottom-right), from the top edge
    for start_c in range(GRID_SIZE):
        vals = [(r, c) for r, c in zip(range(GRID_SIZE), range(start_c, GRID_SIZE))]
        if len(vals) >= 5:
            expected.add(frozenset(vals))
    # Main diagonals (top-left to bottom-right), from the left edge
    for start_r in range(1, GRID_SIZE):
        vals = [(r, c) for r, c in zip(range(start_r, GRID_SIZE), range(GRID_SIZE))]
        if len(vals) >= 5:
            expected.add(frozenset(vals))
    # Anti-diagonals (top-right to bottom-left), from the top edge
    for start_c in range(GRID_SIZE):
        vals = [(r, c) for r, c in zip(range(GRID_SIZE), range(start_c, -1, -1))]
        if len(vals) >= 5:
            expected.add(frozenset(vals))
    # Anti-diagonals (top-right to bottom-left), from the right edge
    for start_r in range(1, GRID_SIZE):
        vals = [(r, c) for r, c in zip(range(start_r, GRID_SIZE), range(GRID_SIZE - 1, -1, -1))]
        if len(vals) >= 5:
            expected.add(frozenset(vals))
    return expected


def test_line_indices_complete():
    """_LINE_INDICES must cover every line of length >= 5 in all 4 directions."""
    indices = caro._LINE_INDICES
    lines = [frozenset(line) for line in indices]
    assert len(lines) == 72, f"expected 72 lines, got {len(lines)}"
    assert len(set(lines)) == 72, "duplicate lines in _LINE_INDICES"
    assert set(lines) == _expected_lines(), "_LINE_INDICES does not match the expected line set"


def test_evaluate_position_snapshot():
    """Refactoring evaluate_position must not change its result."""
    bot = _make_bot()
    game = _make_board()
    assert bot.evaluate_position(game, 1) == 42988


def test_tactical_move_wins_now():
    """Bot has an open four; tactical_move returns the winning square."""
    bot = _make_bot()
    game = GomokuGame()
    # Bot (-1) has a four at row 0, cols 0-3; the only winning square is (0,4).
    game.board[0, 0:4] = -1
    candidates = game.candidate_actions(radius=4)
    assert bot.tactical_move(game, -1, candidates) == 4


def test_tactical_move_blocks_win():
    """Opponent has a four with a single winning reply; tactical_move blocks it."""
    bot = _make_bot()
    game = GomokuGame()
    # Opponent (1) has a four at row 0, cols 0-3; only winning square is (0,4)
    # (the left end is off-board), so step 2 blocks it.
    game.board[0, 0:4] = 1
    candidates = game.candidate_actions(radius=4)
    assert bot.tactical_move(game, -1, candidates) == 4


def test_tactical_move_stops_double_threat():
    """Opponent has two open fours; tactical_move blocks one winning square."""
    bot = _make_bot()
    game = GomokuGame()
    # Opponent (1) has two fours: cols 0-3 (win at (0,4)) and cols 6-9
    # (win at (0,10)). A bot stone at (0,5) blocks the bridge so the only
    # winning replies are (0,4) and (0,10).
    game.board[0, 0:4] = 1
    game.board[0, 6:10] = 1
    game.board[0, 5] = -1
    candidates = game.candidate_actions(radius=4)
    result = bot.tactical_move(game, -1, candidates)
    assert result in (4, 10)
