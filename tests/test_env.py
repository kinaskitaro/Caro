"""Tests pinning the existing GomokuEnv behavior (gomoku_env.py).

These are regression-pinning tests: the environment already exists, so the
expected values below are the current, verified behavior. A failure here
means either the code regressed or an expected value was misread.
"""

import numpy as np

from gomoku_env import GomokuEnv, GRID_SIZE, CENTER
from train_bot import transform_state_action


def test_reset_state_shape():
    env = GomokuEnv()
    s = env.reset()
    assert s.shape == (15, 15, 3)
    assert (s[..., 0] == 1).all()
    assert (s[..., 1] == 0).all()


def test_step_invalid_occupied():
    env = GomokuEnv()
    env.step(0)
    ns, r, done, info = env.step(0)
    assert done is True
    assert r == -1.0
    assert env.winner == "Invalid"


def test_step_out_of_bounds():
    env = GomokuEnv()
    ns, r, done, info = env.step(225)
    assert done is True
    assert r == -1.0


def test_step_win():
    env = GomokuEnv()
    # (row, col, player) — player alternates 1, -1, 1, ... matching current_player.
    moves = [
        (0, 0, 1), (1, 1, -1),
        (0, 1, 1), (1, 2, -1),
        (0, 2, 1), (1, 3, -1),
        (0, 3, 1), (1, 4, -1),
        (0, 4, 1),
    ]
    last = None
    for r, c, player in moves:
        assert env.current_player == player
        ns, reward, done, info = env.step(r * GRID_SIZE + c)
        last = (reward, done)
    assert last[0] == 1.0
    assert last[1] is True
    assert env.winner == 1


def test_first_move_only_center():
    env = GomokuEnv()
    assert env.get_valid_actions_masked() == [112]


def test_masked_includes_block():
    env = GomokuEnv()
    # Opponent has a 4-in-a-row at (0,1)..(0,4); player 1 must block at (0,0) or (0,5).
    env.board[0, 1:5] = -1
    env.current_player = 1
    env.occupied = [(0, c) for c in range(1, 5)]
    env.min_row = 0
    env.max_row = 0
    env.min_col = 1
    env.max_col = 4
    actions = env.get_valid_actions_masked()
    assert 0 in actions
    assert 5 in actions


def test_reward_bounds():
    env = GomokuEnv()
    env.rng = np.random.default_rng(0)
    for _ in range(50):
        if env.game_over:
            break
        actions = env.get_valid_actions_masked()
        if not actions:
            break
        action = actions[int(env.rng.integers(len(actions)))]
        ns, reward, done, info = env.step(action)
        # Terminal rewards (win=1.0, draw=0.0, invalid=-1.0) are handled separately;
        # only intermediate rewards are clipped to [-0.05, 0.12].
        if not done:
            assert -0.05 <= reward <= 0.12


def test_symmetry_transforms():
    s = np.zeros((15, 15, 3), dtype=np.float32)
    s[2, 3, 1] = 1.0
    s[4, 7, 1] = 1.0
    s[6, 6, 2] = 1.0
    s[10, 10, 1] = 1.0
    a = 7 * GRID_SIZE + 7
    for m in range(8):
        s2, a2 = transform_state_action(s, a, m)
        # Rotations invert to (4 - m) % 4; reflections are self-inverse.
        inv = (4 - m % 4) % 4 if m < 4 else m
        s3, a3 = transform_state_action(s2, a2, inv)
        assert np.array_equal(s3, s), f"state mismatch for m={m}"
        assert a3 == a, f"action mismatch for m={m}"


def _random_board(rng, n_stones):
    """Build a GomokuEnv with n_stones random stones (direct board setup)."""
    env = GomokuEnv()
    board = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int64)
    occupied = []
    cells = rng.choice(GRID_SIZE * GRID_SIZE, size=n_stones, replace=False)
    for idx in cells:
        r = int(idx // GRID_SIZE)
        c = int(idx % GRID_SIZE)
        player = 1 if (idx % 2 == 0) else -1
        board[r, c] = player
        occupied.append((r, c))
    env.board = board
    env.occupied = occupied
    env.min_row = min(r for r, c in occupied)
    env.max_row = max(r for r, c in occupied)
    env.min_col = min(c for r, c in occupied)
    env.max_col = max(c for r, c in occupied)
    env.current_player = 1
    return env


def _reference_masked_actions(env, radius=3):
    """Inline copy of the ORIGINAL get_valid_actions_masked (pre-refactor).

    Used to verify the numpy-mask refactor produces the same candidate set.
    """
    board = env.board

    if not env.occupied:
        return [CENTER * GRID_SIZE + CENTER]

    radius = max(1, int(radius))
    candidates = set()

    min_r = max(0, env.min_row - radius)
    max_r = min(GRID_SIZE - 1, env.max_row + radius)
    min_c = max(0, env.min_col - radius)
    max_c = min(GRID_SIZE - 1, env.max_col + radius)

    occupied = env.occupied
    for r in range(min_r, max_r + 1):
        for c in range(min_c, max_c + 1):
            if board[r, c] != 0:
                continue
            for other_r, other_c in occupied:
                if abs(other_r - r) <= radius and abs(other_c - c) <= radius:
                    candidates.add(r * GRID_SIZE + c)
                    break

    player = env.current_player
    opponent = -player
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if board[r, c] != 0:
                continue
            action = r * GRID_SIZE + c
            board[r, c] = player
            own_win = env._check_winner(r, c, player)
            board[r, c] = 0
            if own_win:
                candidates.add(action)
                continue
            board[r, c] = opponent
            opponent_win = env._check_winner(r, c, opponent)
            board[r, c] = 0
            if opponent_win:
                candidates.add(action)

    if not candidates:
        return env.get_valid_actions()
    return sorted(candidates)


def test_masked_matches_reference():
    """The numpy-mask refactor must produce the same candidate set as the
    original loop-based implementation.
    """
    rng = np.random.default_rng(42)
    for i in range(20):
        n_stones = int(rng.integers(10, 61))
        env = _random_board(rng, n_stones)
        expected = _reference_masked_actions(env)
        actual = env.get_valid_actions_masked()
        assert set(expected) == set(actual), (
            f"masked actions mismatch for {n_stones} stones"
        )
