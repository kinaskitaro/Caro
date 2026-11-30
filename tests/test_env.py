"""Tests pinning the existing GomokuEnv behavior (gomoku_env.py).

These are regression-pinning tests: the environment already exists, so the
expected values below are the current, verified behavior. A failure here
means either the code regressed or an expected value was misread.
"""

import numpy as np

from gomoku_env import GomokuEnv, GRID_SIZE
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
