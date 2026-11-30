---
id: tests
type: module-design
status: draft
title: tests/ — Test Suite
parent: caro-architecture
depends-on:
  - caro-app
  - gomoku-env
  - train-bot
---

# tests/ — Test Suite

## Responsibility

The pytest suite pinning game logic, environment behavior, and model architecture, so
changes can't regress them.

## Boundary

- Allowed deps: pytest, numpy, torch, and the project modules (`caro`, `gomoku_env`,
  `train_bot`).
- Run with `python -m pytest tests/ -v`; all changes must pass before committing.

## Contracts

- Pins the game rules and tactical helpers (`GomokuGame`), the environment rewards and
  valid-action masking (`GomokuEnv`), and the model architecture consistency between
  `caro.py` and `train_bot.py`.

## Status note

Planned by the EGM plan (phase 1); not yet implemented in this workspace.
