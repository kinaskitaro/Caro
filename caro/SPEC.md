---
id: caro-app
type: module-design
status: draft
title: caro.py — Playable App
parent: caro-architecture
---

# caro.py — Playable App

## Responsibility

The playable app: Gomoku game logic, the DQN bot, and the pygame UI. It is self-contained
— it imports nothing from `gomoku_env.py` or `train_bot.py`, so the game runs without the
training stack.

The file is one module with five components:

- `GomokuGame` — game logic: board, moves, win/draw detection, and the tactical helpers
  (would-win, winning moves, position scoring, winning-reply counting).
- `GomokuDQN` / `ResidualBlock` — the Dueling DQN network (must stay structurally
  identical to the copy in `train_bot.py` — see `caro-architecture`).
- `DQNBot` — move selection: tactical layer (win / block / double-threat), optional
  negamax search, and DQN inference.
- `GomokuUI` — pygame UI: board rendering, input, and the AI turn.
- `main` — entry point; picks the level (default `hard`) and runs the game.

## Boundary

- Allowed deps: numpy, pygame, torch. No project imports.
- Forbidden: importing from `train_bot.py` or `gomoku_env.py`; changing the `GomokuDQN`
  architecture (would break loading of trained models).

## Contracts

- The human is player 1, the bot is -1; the human always moves first.
- The tactical layer always runs before DQN in `DQNBot.get_move` (win / block /
  double-threat correctness).
- Trained models load from `models/bot_{level}.pth` with `weights_only=False` and dict
  key `"policy_net"`; if the model file is missing, the bot falls back to the tactical
  layer.
- The first move is always the center.
- Level behavior is driven by `LEVEL_CONFIG` (easy / medium / hard): random probability,
  candidate radius, top-k, and search settings.
