# Caro — Gomoku AI Game

A Gomoku (five-in-a-row) game where you play against a neural-network opponent.
The AI is a **Dueling DQN** (Deep Q-Network) trained by self-play, fronted by a
deterministic **tactical layer** that always wins/block/double-threats before the
network gets a vote.

The app is a single-file pygame window. Training and evaluation are separate
command-line scripts. No framework, no web/mobile layer — just Python, PyTorch,
and pygame.

---

## Table of contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Playing](#playing)
- [How the AI works](#how-the-ai-works)
- [Training](#training)
- [Evaluating models](#evaluating-models)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Model files](#model-files)

---

## Features

- **Human vs. AI** on a standard 15×15 Gomoku board (five-in-a-row wins).
- **Three difficulty levels** — `easy`, `medium`, `hard` — each with its own
  neural network, search depth, and randomness profile.
- **Tactical layer** that always takes immediate wins, blocks immediate losses,
  and detects double threats before consulting the network.
- **Dueling DQN** policy network (value + advantage heads) for move ranking.
- **Optional search** (threat-space + quiescence) on medium/hard, time- and
  node-bounded so the UI never freezes.
- **Background AI turns** — the AI thinks on a worker thread so the window stays
  responsive while it plays.
- **Undo** (`U`) — revert your last move and take back control.
- **Win/loss/draw stats** shown in the bottom bar across games.
- **AI vs AI mode** (`S` starts it, `space` stops it) — watch two bots play each other at the current level.
- **Self-play training** pipeline with prioritized replay, n-step returns, a
  target network, and mixed-precision (AMP) training.
- **Self-play evaluation** to compare two trained models head-to-head.
- **pytest suite** that pins game rules, environment behavior, and model
  architecture consistency.

---

## Requirements

- **Python** 3.10+ (tested on 3.13)
- **PyTorch** (CPU works; GPU accelerates training). If you have an NVIDIA GPU,
  install the CUDA build of PyTorch.
- **pygame** for the game window.
- **numpy** for board/state handling.
- **pytest** for the test suite.

> **GPU is optional.** The app and trainer both run on CPU. Training is much
> faster on a GPU, but it is not required to play or to train at low step counts.

---

## Installation

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the four runtime dependencies:

```text
numpy>=2.0.0
torch>=2.0.0
pygame>=2.5.0
pytest>=8.0.0
```

---

## Playing

```bash
python caro.py [easy|medium|hard]
```

The level argument is optional and defaults to `hard`.

```bash
python caro.py easy      # easiest opponent
python caro.py medium    # middle
python caro.py hard      # default, strongest opponent
```

When the app starts it prints the detected device (CPU/GPU) and the control
legend.

### Controls

| Input | Action |
|-------|--------|
| Left click | Place your stone on an empty square |
| `R` | Restart the current game |
| `1` | Switch to **easy** (restarts the game) |
| `2` | Switch to **medium** (restarts the game) |
| `3` | Switch to **hard** (restarts the game) |
| `U` | Undo the last move |
| `S` | Start AI vs AI simulation (two bots at the current level) |
| Space | Stop the AI vs AI simulation |
| `ESC` | Quit |

You play as **X** (stone `1`); the AI plays as **O** (stone `-1`). The board is
drawn with your stones and the AI's stones in different colors, and the UI shows
whose turn it is. While the AI is thinking, a "thinking" indicator is shown and
the window remains clickable.

### Model fallback

The app loads `models/bot_<level>.pth` for the selected level. If the model file
is missing, it prints a warning and falls back to the **tactical layer only** —
the game still works, but the AI will be much weaker (it only knows how to win,
block, and create double threats, with no learned policy).

> **The trained models are not included in the repository** (they are large —
> see [Model files](#model-files)). Train them with `train_bot.py` or download
> them from a GitHub release before playing at medium/hard.

---

## How the AI works

The AI is a two-stage decision pipeline. For each AI turn, `DQNBot.get_move()`
does the following, in order:

1. **Empty board** — play the center square.
2. **Tactical layer** — `tactical_move()` scans the candidate squares and returns
   an immediate move if one exists:
   - Take an immediate win (complete five in a row).
   - Block an immediate loss (stop the opponent from completing five).
   - Create a double threat (two separate ways to win next turn).

   The tactical layer **always runs before the DQN** and its result is final when
   it finds a move. This guarantees the AI never blunders a win or a loss.
3. **Easy randomness** — on the `easy` level, with probability `random_probability`
   (0.45) it instead picks a random candidate, so it is beatable.
4. **DQN ranking** — the network scores all candidate squares and returns the
   top-`top_k` moves.
5. **Search (medium/hard only)** — `search_move()` runs a bounded threat-space +
   quiescence search over the top candidates to pick the best move. It is bounded
   by a time limit and a node limit so it cannot hang the UI.
6. **Fallback** — if none of the above produced a move, it returns the best DQN
   candidate, or a random candidate as a last resort.

### Level configuration (inference)

| Level | Random prob. | Radius | Top-K | Search | Threat search | Search bounds |
|-------|:------------:|:------:|:-----:|:------:|:-------------:|---------------|
| `easy` | 0.45 | 2 | 3 | off | off | — |
| `medium` | 0.10 | 3 | 8 | on | on | depth 3, branch 8, tactical scan 14 |
| `hard` | 0.02 | 3 | 12 | on | on | depth 4, branch 8, time 1.50 s, node limit 18 000, quiescence depth 2 |

- **Radius** — how far from existing stones the bot considers when generating
  candidate moves (smaller radius = faster, but may miss distant threats).
- **Top-K** — how many network-scored moves are kept before search.
- **Search bounds** — keep the search bounded so the UI stays responsive.

### The network

`GomokuDQN` is a dueling network:

- **Stem:** a `3 → 96` convolution (the state is 3 channels: empty / current
  player / opponent), followed by `BatchNorm2d` + `ReLU`.
- **Residual blocks:** six `ResidualBlock(96)` blocks.
- **Trunk:** a `96 → 64` convolution, `BatchNorm2d` + `ReLU`.
- **Value head:** `64 → 32` (1×1 conv) → FC `750 → 256 → 1`.
- **Advantage head:** `64 → 32` (1×1 conv) → FC `750 → 256 → 225` (one output per
  board square).
- **Output:** `value + advantage − mean(advantage)` (the advantage is mean-
  centered so the value head stays well-scaled).

The input state is **player-relative**: channel 0 = empty, channel 1 = current
player's stones, channel 2 = opponent's stones. The same network is used for both
players, so it is symmetric and reusable.

The same architecture is defined in both `caro.py` (the bot) and
`train_bot.py` (the trainer) and the test suite asserts they are structurally
identical, so a trained checkpoint loads with `strict=True` in either direction.

---

## Training

Train a model by self-play. The trainer plays the policy network against itself
in a gym-style environment, stores transitions in a prioritized replay buffer,
and updates the network with n-step returns.

```bash
python train_bot.py --level hard --steps 10000
```

### How training works

For each level the trainer:

1. **Creates two networks** — a `policy_net` (learned) and a `target_net` (a
   frozen copy used to compute Q-targets). The target network is updated every
   `target_update` steps.
2. **Plays self-play games** in `GomokuEnv`, selecting actions with ε-greedy
   sampling (ε decays from `epsilon_start` to `epsilon_end` over
   `epsilon_decay` steps, with a `random_floor` so it never becomes fully
   deterministic).
3. **Buffers transitions** in a `PrioritizedReplay` buffer (capacity per level,
   `alpha=0.6` for priority weighting) and an `NStepBuffer` that builds
   perspective-aware n-step returns. Because the board perspective flips after
   every move, the n-step return is signed alternately:
   `R = r0 − γ·r1 + γ²·r2 − …`, with the bootstrap sign `(-1)^n`.
4. **Trains every `train_every` steps** with an `AdamW` optimizer
   (`weight_decay=1e-4`) on batches of size `batch_size`, using the target
   network for the Q-target. Training uses AMP (mixed precision) when a GPU is
   available.
5. **Saves checkpoints** every `checkpoint_every` steps to `models/`.
6. **Evaluates the new model** — after training completes it compares the pre-run checkpoint against the final model with a 50-game self-play match (skipped with a note when no previous checkpoint exists).

### Level configuration (training)

| Level | Steps | γ (gamma) | Learning rate | Replay capacity | N-step | Radius | ε (start→end) | Random floor |
|-------|------:|:---------:|:-------------:|:---------------:|:------:|:------:|:-------------:|:------------:|
| `easy` | 100 000 | 0.985 | 3e-4 | 250 000 | 3 | 2 | 1.0 → 0.10 | 0.08 |
| `medium` | 300 000 | 0.992 | 2e-4 | 400 000 | 3 | 3 | 1.0 → 0.05 | 0.03 |
| `hard` | 1 000 000 | 0.997 | 1.5e-4 | 750 000 | 4 | 4 | 1.0 → 0.02 | 0.01 |

The `hard` level also carries search parameters (depth 5, branch 16, tactical
scan 28, root scan 30, quiescence depth 7, quiescence scan 16) used when the
trained model is played.

### Training flags

| Flag | Default | Description |
|------|:-------:|-------------|
| `--level` | `hard` | Level to train: `easy`, `medium`, or `hard` |
| `--steps` | `None` | Train only this many *extra* steps. Omit to train the full level (its `steps` config). |
| `--resume` | `None` | Resume from a checkpoint file (e.g. `models/bot_hard_100000.pth`) |
| `--seed` | `42` | Random seed (seeds everything for reproducibility) |
| `--checkpoint-every` | `25000` | Save a checkpoint every N steps |
| `--log-every` | `1000` | Log progress every N steps |

> **Resuming:** pass `--resume models/bot_hard_100000.pth --steps 100000` to
> continue training from a saved checkpoint. The checkpoint must be the one
> produced by this trainer (it stores the policy net, optimizer state, and
> counters).

### Example: train the hard model from scratch

```bash
python train_bot.py --level hard
```

This trains for the full 1 000 000 steps and saves checkpoints to `models/`.
The final model is saved as `models/bot_hard.pth`.

---

## Evaluating models

Compare two trained models with a head-to-head self-play match. The first player
alternates each game so the advantage is not biased by who moves first.

```bash
python train_bot.py --eval-a models/bot_easy.pth --eval-b models/bot_hard.pth --games 50
```

| Flag | Default | Description |
|------|:-------:|-------------|
| `--eval-a` | `None` | Path to model A's checkpoint |
| `--eval-b` | `None` | Path to model B's checkpoint |
| `--games` | `100` | Number of self-play games to play |

The evaluation loads each model's `policy_net`, plays `games` full games, and
prints the win/loss/draw split for both models.

> Note: when both `--eval-a` and `--eval-b` are supplied, the script runs
> evaluation and skips training.

---

## Testing

The project has a local pytest suite that pins the core behavior so refactors and
AI changes don't silently break the game rules, the environment, or the model
architecture.

```bash
python -m pytest tests/ -v
```

The suite covers:

- **`tests/test_game.py`** — `GomokuGame` rules: five-in-a-row wins (straight,
  diagonal, anti-diagonal), non-win for four-in-a-row, occupied-square rejection,
  full-board draw, `would_win`, candidate generation, position scoring, and
  double-threat counting.
- **`tests/test_env.py`** — `GomokuEnv` behavior: reset state shape, invalid
  (occupied/out-of-bounds) actions, win detection, first-move-only-center rule,
  masked valid actions, reward bounds, and the 8 board-symmetry transforms.
- **`tests/test_model.py`** — `GomokuDQN` architecture: structural consistency
  between `caro.py` and `train_bot.py` (both directions, `strict=True`), forward
  output shape, and dueling mean-centering.
- **`tests/test_search.py`** — tactical layer behavior: immediate wins, blocks,
  double threats, line precomputation completeness.
- **`tests/test_bot.py`** — AI vs AI mode completes a game and returns a valid winner.
- **`tests/test_ui_thread.py`** — input/key guards while background AI work is in flight.
- **`tests/test_bench.py`** — performance benchmarks (evaluator, tactical scan, masked actions).

> The test suite is kept local only and is not included in the repository; it runs
> on a checkout that has `tests/` present.

---

## Project structure

```
Caro/
├── caro.py               # Game logic, DQN bot, and pygame UI (the playable app)
├── gomoku_env.py         # Gym-style environment used for training
├── train_bot.py          # DQN trainer and self-play evaluator
├── requirements.txt      # Python dependencies
├── pytest.ini            # pytest configuration (testpaths = tests)
├── README.md
├── models/               # Trained models (NOT tracked in git; local only)
│   ├── bot_easy.pth
│   ├── bot_medium.pth
│   └── bot_hard.pth
└── docs/                 # Design specs and the enhancement plan
    ├── EGM_PLAN.md       # Enhancement plan (design + implementation)
    ├── architecture.md   # Architecture overview
    └── goal-and-requirements.md
```

> **Not included in the repository:** the pytest suite (`tests/`) and the per-module
> `SPEC.md` files are kept local only — they are not tracked or pushed to GitHub.

### File responsibilities

| File | Purpose |
|------|---------|
| `caro.py` | The playable app: `GomokuGame` (rules), `GomokuDQN` (network), `DQNBot` (tactical + DQN + search decision loop), and `GomokuUI` (pygame window). |
| `gomoku_env.py` | `GomokuEnv`, a gym-style environment for training: `reset`, `step`, valid-action masking, intermediate rewards, pattern scoring, and board rendering. |
| `train_bot.py` | `Trainer` (self-play DQN training with prioritized replay + n-step returns), `evaluate_models` (self-play evaluation), and the CLI entry point. |
| `docs/EGM_PLAN.md` | The enhancement plan this project was built against. |

---

## Model files

The trained models are **large** and are **not committed to git**:

| File | Size (approx.) |
|------|:--------------:|
| `models/bot_easy.pth` | ~39 MB |
| `models/bot_medium.pth` | ~772 MB |
| `models/bot_hard.pth` | ~1.4 GB |

They are excluded via `.gitignore` (`models/`). To get a model you must either:

1. **Train it** with `python train_bot.py --level <level>` (see [Training](#training)), or
2. **Download it** from a GitHub release.

Without a model file, the app falls back to the tactical layer only (see
[Model fallback](#model-fallback)).
