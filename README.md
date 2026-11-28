# Caro — Gomoku AI Game

A Gomoku (five-in-a-row) game with a Dueling DQN opponent. The AI uses a
tactical layer (win / block / double-threat detection) in front of a neural
network, and the trained models ship with the repo.

## Install

```bash
pip install -r requirements.txt
```

## Play

```bash
python caro.py [easy|medium|hard]
```

Default level is `hard`.

> The trained models are **not** included in the repository. Either train them with
> `python train_bot.py --level hard` or download them from a GitHub release.

Controls:

- Left click — place a stone
- `R` — restart the game
- `1` / `2` / `3` — switch level to easy / medium / hard
- `ESC` — quit

## Train

```bash
python train_bot.py --level hard --steps 10000
```

Useful flags:

- `--level easy|medium|hard` (default `hard`)
- `--steps N` — train only N extra steps (omit to train the full level)
- `--resume models/bot_hard_100000.pth` — resume from a checkpoint
- `--seed 42` — random seed (default 42)
- `--checkpoint-every 25000` — save a checkpoint every N steps
- `--log-every 1000` — log every N steps

## Evaluate

```bash
python train_bot.py --eval-a models/bot_easy.pth --eval-b models/bot_hard.pth --games 50
```

Runs a self-play match between two saved models.

## Test

```bash
python -m pytest tests/ -v
```

## Project structure

| File | Purpose |
|------|---------|
| `caro.py` | Game logic, DQN bot, and pygame UI (the playable app) |
| `gomoku_env.py` | Gym-style environment used for training |
| `train_bot.py` | DQN trainer and self-play evaluator |
| `models/` | Trained models (not tracked in git — train with `train_bot.py` or download from a GitHub release) |
| `tests/` | pytest suite pinning game, environment, and model behavior |
| `EGM_PLAN.md` | Enhancement plan (design + implementation) |
| `requirements.txt` | Python dependencies |
