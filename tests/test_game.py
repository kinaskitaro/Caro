"""Tests pinning the existing GomokuGame behavior (caro.py).

These are regression-pinning tests: the game logic already exists, so the
expected values below are the current, verified behavior. A failure here
means either the code regressed or an expected value was misread.
"""

from caro import GomokuGame, GomokuUI, GRID_SIZE


def test_check_winner_five_in_a_row():
    game = GomokuGame()
    game.board[0, 0:5] = 1
    assert game.check_winner(0, 2, 1) is True


def test_check_winner_four_not_win():
    game = GomokuGame()
    game.board[0, 0:4] = 1
    assert game.check_winner(0, 1, 1) is False


def test_check_winner_diagonal():
    game = GomokuGame()
    for i in range(5):
        game.board[i, i] = 1
    assert game.check_winner(2, 2, 1) is True


def test_check_winner_anti_diagonal():
    game = GomokuGame()
    for i in range(5):
        game.board[i, 4 - i] = 1
    assert game.check_winner(2, 2, 1) is True


def test_make_move_occupied_returns_false():
    game = GomokuGame()
    assert game.make_move(0, 1) is True
    assert game.make_move(0, 1) is False
    assert game.board[0, 0] == 1


def test_make_move_win_sets_winner():
    game = GomokuGame()
    moves = [
        (0, 1), (15, -1),
        (1, 1), (16, -1),
        (2, 1), (17, -1),
        (3, 1), (18, -1),
        (4, 1),
    ]
    for action, player in moves:
        assert game.make_move(action, player) is True
    assert game.game_over
    assert game.winner == 1


def test_make_move_full_board_draw():
    game = GomokuGame()
    # Fill with a pattern that has no 5-in-a-row in any direction.
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            game.board[r, c] = 1 if (r + 2 * c) % 5 == 0 else -1
    # Leave the last cell empty.
    game.board[14, 14] = 0
    # No existing win on any occupied cell.
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if game.board[r, c] != 0:
                assert not game.check_winner(r, c, game.board[r, c])
    # Final move fills the board -> draw.
    assert game.make_move(14 * GRID_SIZE + 14, 1) is True
    assert game.game_over
    assert game.winner == 0


def test_would_win():
    game = GomokuGame()
    game.board[0, 0:4] = 1
    assert game.would_win(4, 1) is True
    assert game.board[0, 4] == 0


def test_candidate_actions_empty_board():
    game = GomokuGame()
    assert game.candidate_actions(radius=3) == [112]


def test_candidate_actions_only_empty_near_stones():
    game = GomokuGame()
    game.board[0, 0] = 1
    assert set(game.candidate_actions(radius=1)) == {1, 15, 16}


def test_position_score_open_four():
    game = GomokuGame()
    game.board[0, 1:4] = 1
    assert game.position_score(4, 1) == 100000 + 20


def test_position_score_open_three():
    game = GomokuGame()
    game.board[0, 1:3] = 1
    assert game.position_score(3, 1) == 8000 + 19


def test_count_winning_replies_double_threat():
    game = GomokuGame()
    game.board[0, 0:4] = 1
    game.board[0, 6:10] = 1
    assert game.count_winning_replies(1, 7 * 15 + 7) == 2


def _make_ui():
    """Create a GomokuUI without running __init__ (which loads the model)."""
    ui = GomokuUI.__new__(GomokuUI)
    ui.game = GomokuGame()
    ui.stats = {"win": 0, "loss": 0, "draw": 0}
    return ui


def test_stats_win():
    ui = _make_ui()
    # Human has a four at row 0, cols 0-3; (0,4) wins
    ui.game.board[0, 0:4] = 1
    ui.game.make_move(0 * 15 + 4, 1)
    assert ui.game.game_over is True
    ui._update_stats()
    assert ui.stats["win"] == 1
    assert ui.stats["loss"] == 0
    assert ui.stats["draw"] == 0


def test_stats_loss():
    ui = _make_ui()
    # Bot has a four at row 0, cols 0-3; (0,4) wins for bot
    ui.game.board[0, 0:4] = -1
    ui.game.make_move(0 * 15 + 4, -1)
    assert ui.game.game_over is True
    ui._update_stats()
    assert ui.stats["loss"] == 1
    assert ui.stats["win"] == 0
    assert ui.stats["draw"] == 0


def test_stats_draw():
    ui = _make_ui()
    ui.game.game_over = True
    ui.game.winner = 0
    ui._update_stats()
    assert ui.stats["draw"] == 1


def test_stats_noop_when_not_over():
    ui = _make_ui()
    ui.game.make_move(0 * 15 + 0, 1)
    ui._update_stats()
    assert ui.stats["win"] == 0
    assert ui.stats["loss"] == 0
    assert ui.stats["draw"] == 0


def test_undo_restores_board_and_player():
    game = GomokuGame()
    # Human plays (0,0), bot plays (1,1)
    game.make_move(0 * 15 + 0, 1)
    game.make_move(1 * 15 + 1, -1)
    game.undo()
    assert game.board[1, 1] == 0
    assert game.current_player == game.bot
    assert game.last_move == (0, 0)


def test_undo_at_start_noop():
    game = GomokuGame()
    assert game.undo() is False


def test_undo_after_game_over():
    game = GomokuGame()
    # Human has a four at row 0, cols 0-3; (0,4) wins
    game.board[0, 0:4] = 1
    game.make_move(0 * 15 + 4, 1)
    assert game.game_over is True
    assert game.winner == 1
    assert game.undo() is True
    assert game.game_over is False
    assert game.board[0, 4] == 0
