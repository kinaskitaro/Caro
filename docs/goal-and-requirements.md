---
id: caro-goals
type: goal-and-requirements
status: draft
title: Caro — Goal & Requirements
---

# Caro — Goal & Requirements

## Goal

Caro is a Gomoku (five-in-a-row) game with a Dueling DQN opponent. The AI combines a
tactical layer (win / block / double-threat detection) with a neural network, and the
trained models ship with the repo. The project's goal is to turn the working prototype
into a polished, reliable app: a responsive UI, verified game/AI logic, faster per-turn
computation, and user-facing conveniences.

## Problem

- The window freezes for seconds while Hard mode thinks.
- Game rules, environment rewards, and model architecture have zero test coverage, so
  every change is risky.
- The AI's tactical layer and search evaluator are the slowest paths.
- There are no user-facing conveniences (undo, stats, AI vs AI).

## Audience

Local players of the game and developers who train and evaluate models. (Inferred from
the README; not stated in the repo.)

## Capabilities

- Play Gomoku (15×15, five or more in a row wins) against a DQN bot in a pygame UI at
  three levels (easy / medium / hard); the human plays as player 1, the bot as -1, and
  the human moves first.
- The bot resolves each move with a tactical layer (win, block, double-threat) in front
  of an optional negamax search and Dueling DQN inference; when no trained model is
  available, the bot falls back to the tactical layer.
- The UI stays responsive while the AI thinks.
- Undo, win/loss/draw stats, and AI vs AI play in the UI.
- Train bots via self-play with prioritized replay, n-step learning, and symmetry
  augmentation, with per-level configs (easy / medium / hard).
- Evaluate trained models via self-play matches between two saved models, and run a
  self-play evaluation after each training run.

## Non-Goals

- No new dependencies, no framework migration, no mobile/web port.
- No online multiplayer.
- No MCTS or new network architecture (deferred to a follow-up project).
- No changes to the DQN network architecture in `caro.py` / `train_bot.py` (they must
  remain mutually loadable).
- No retraining of existing models as part of this work — training improvements only
  affect the pipeline; existing `models/*.pth` keep working.
