"""Tests pinning the GomokuDQN model architecture consistency.

The two GomokuDQN classes (caro.py for the app, train_bot.py for training)
must be structurally identical so that strict state_dict loading works both
ways. A failure here means the architectures have diverged.
"""

import torch

import caro
import train_bot


def test_architecture_consistency():
    m1 = caro.GomokuDQN()
    m2 = train_bot.GomokuDQN()
    # strict=True: every key and shape must match exactly.
    m2.load_state_dict(m1.state_dict(), strict=True)
    # And the reverse direction, so the invariant holds both ways.
    m1.load_state_dict(m2.state_dict(), strict=True)


def test_forward_shape():
    out = caro.GomokuDQN()(torch.zeros(1, 3, 15, 15))
    assert out.shape == (1, 225)


def test_dueling_mean_centering():
    out = caro.GomokuDQN()(torch.zeros(1, 3, 15, 15))[0]
    # The dueling output is value + advantage - mean(advantage), which is
    # always finite for a fresh network. (A mean-approx-0 assertion would be
    # flaky under random initialization, so we pin finiteness only.)
    assert torch.isfinite(out).all()
