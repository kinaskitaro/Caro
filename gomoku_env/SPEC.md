---
id: gomoku-env
type: module-design
status: draft
title: gomoku_env.py — Training Environment
parent: caro-architecture
---

# gomoku_env.py — Training Environment

## Responsibility

Gym-style environment for training the DQN bot: reset/step over a 15×15 Gomoku game,
player-relative states, zero-sum rewards, and compact valid-action generation. Designed
for self-play, DQN, Double DQN, n-step learning, prioritized replay, and symmetry
augmentation.

## Boundary

- Allowed deps: numpy, pygame. No project imports.
- Forbidden: changing the state or reward conventions (see `caro-architecture`).

## Contracts

- `reset()` returns a state of shape (15, 15, 3), player-relative (0 = empty, 1 = current
  player, 2 = opponent); the first move is always player 1.
- `step(action)` returns (next_state, reward, done, info); the reward belongs to the
  player who just moved, and `next_state` is from the opponent's perspective.
- Rewards: win +1.0, draw 0.0, intermediate rewards clipped to [-0.05, 0.12].
- `get_valid_actions_masked()` returns the center only on the first move; afterwards,
  empty cells within the action radius of any stone, always including immediate wins and
  blocks.
