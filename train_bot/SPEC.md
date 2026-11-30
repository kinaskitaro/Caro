---
id: train-bot
type: module-design
status: draft
title: train_bot.py — Trainer & Evaluator
parent: caro-architecture
depends-on:
  - gomoku-env
---

# train_bot.py — Trainer & Evaluator

## Responsibility

DQN training pipeline and self-play evaluation: per-level configs, prioritized replay,
n-step buffer, symmetry augmentation, and evaluation via self-play matches between two
saved models.

## Boundary

- Allowed deps: numpy, torch, and `gomoku_env` (`GomokuEnv`, `GRID_SIZE`).
- Forbidden: importing from `caro.py`; the network must stay structurally identical to
  `caro.py`'s copy (see `caro-architecture`).

## Contracts

- `LEVELS` holds per-level configs (easy / medium / hard): steps, batch size, gamma,
  learning rate, epsilon schedule, replay capacity, n-step, and PER parameters.
- Checkpoints save to `models/bot_{level}.pth` with dict key `"policy_net"`.
- `evaluate_models(a, b, games)` runs self-play matches between two saved models.

## Known limitations

- `LEVELS["hard"]` carries search parameters (`search_depth`, `search_branch`,
  `search_tactical_scan`, `root_tactical_scan`, `quiescence_depth`, `quiescence_scan`)
  that the `Trainer` never reads — dead config. The live search parameters live in
  `caro.py`'s `LEVEL_CONFIG`.
