---
id: caro-architecture
type: architecture-design
status: draft
title: Caro — Architecture
parent: caro-goals
---

# Caro — Architecture

## Topology

Caro is a flat Python project with three top-level modules plus a test suite:

- `caro.py` — the playable app: game logic, DQN bot, and pygame UI.
- `gomoku_env.py` — Gym-style environment used for training.
- `train_bot.py` — DQN trainer and self-play evaluator.
- `tests/` — pytest suite pinning game, environment, and model behavior (planned by the
  EGM plan; not yet implemented in this workspace).

The project intentionally keeps one large feature file per module rather than a package
structure: lowest risk, preserves trained-model compatibility, and matches the project's
established pattern (EGM plan, approach 1).

## Dependency edges

- `train_bot.py` → `gomoku_env.py` (imports `GomokuEnv`, `GRID_SIZE`).
- `caro.py` has no project imports — it is self-contained so the game runs without the
  training stack.
- `tests/` → `caro.py`, `gomoku_env.py`, `train_bot.py`.

## Invariants

- **Network consistency.** `GomokuDQN` in `caro.py` and `train_bot.py` must remain
  structurally identical: strict `load_state_dict` must work both ways, so trained models
  load in the game and the trainer produces compatible models. The network is duplicated
  across the two files so each stays self-contained (inferred — the repo only states the
  consistency constraint).
- **State convention.** States are 3-channel and player-relative: 0 = empty, 1 = current
  player, 2 = opponent.
- **Zero-sum reward.** The reward belongs to the player who just moved; `next_state` is
  from the opponent's perspective, so `target = reward - gamma * Q(next_state)` with sign
  flip for odd n-step.
