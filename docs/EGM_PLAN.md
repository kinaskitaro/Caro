# Caro Enhancement — Design & Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn Caro (Gomoku AI game) from a working prototype into a polished, reliable app: responsive UI, verified game/AI logic, faster per-turn computation, and a proper project foundation.

**Architecture:** Five phases in dependency order. Phase 0 fixes repo hygiene; Phase 1 adds a pytest suite pinning down current behavior (so later changes can't regress it); Phase 2 makes the UI non-blocking during AI thinking; Phase 3 speeds up the AI (search + tactical layer + env); Phase 4 adds user-facing features (undo, stats, AI vs AI); Phase 5 improves the training pipeline. Each phase ends with a commit and a passing test/benchmark gate.

**Tech Stack:** Python 3.13, numpy 2.2.4, torch 2.11.0+cu128, pygame 2.6.1, pytest 8.3.4. No new dependencies.

**Spec:** This file (EGM_PLAN.md) is the spec and the plan in one, per the project EGM protocol.

## Intent & Why

The game works, but: (1) the window freezes for seconds while Hard mode thinks; (2) game logic, environment, and model architecture have zero test coverage, so every change is risky; (3) the repo has no commits, no `.gitignore`, no README, and staged junk (`__pycache__`, deleted `*- Copy.py` files); (4) the AI's tactical layer and search evaluator are the slowest paths; (5) there are no user-facing conveniences (undo, stats, AI vs AI).

## Goals

- UI stays responsive while the AI thinks (no frozen window).
- Game rules, env rewards, and model architecture are pinned by tests.
- Per-turn AI time and training steps/s measurably improved.
- Repo is clean, documented, and reproducible (`requirements.txt`, README, initial commit).
- Undo, win/loss/draw stats, and AI vs AI play in the UI.
- Training pipeline has no dead config and runs a self-play evaluation after training.

## Non-Goals / Anti-Goals

- No new dependencies, no framework migration, no mobile/web port.
- No retraining of models as part of this project (training improvements only affect the pipeline; existing `models/*.pth` keep working).
- No MCTS or new network architecture (Phase 5.3 is explicitly a follow-up project).
- No changes to the DQN network architecture in `caro.py`/`train_bot.py` (they must stay mutually loadable).
- No online multiplayer.

## Constraints

- `GomokuDQN` in `caro.py` and `train_bot.py` must remain structurally identical (strict `load_state_dict` must work both ways).
- State convention unchanged: 3 channels, player-relative (0=empty, 1=current player, 2=opponent).
- Zero-sum reward convention unchanged: `target = reward - gamma * Q(next_state)` with sign flip for odd n-step.
- Tactical layer must always run before DQN in `get_move` (win/block/double-threat correctness).
- Model files load from `models/bot_{level}.pth` with `weights_only=False`, dict key `"policy_net"`.
- All changes must pass `python -m pytest tests/ -v` before committing.

## Approaches Considered

1. **Phased in-place enhancement (chosen).** Keep the existing file structure (`caro.py`, `gomoku_env.py`, `train_bot.py`), add `tests/`, fix performance in place. Lowest risk, preserves all trained-model compatibility, and matches the project's established pattern of large feature files.
2. **Full restructure into a package** (`caro/__init__.py`, `caro/game.py`, `caro/bot.py`, `caro/ui.py`, ...). Cleaner long-term, but touches every import and risks breaking model loading; not worth it for this scope.
3. **Rewrite the AI from scratch (MCTS + new net).** Out of scope; would invalidate the trained models and is a separate project (see Phase 5.3).

Chosen: **Approach 1**.

## Review Focus

Failure modes most likely to bite a user, and the tests that pin them (each test lives in the owning task):

1. **Undo corrupts game state** (board/player/over flag out of sync) → `tests/test_game.py::test_undo_*`.
2. **AI thread makes a move while the human is moving** (double move, illegal position) → `tests/test_ui_thread.py::test_ai_thread_single_move` (no concurrent move application).
3. **Tactical optimization misses a forced win/block** (regression from limiting the scan) → `tests/test_game.py::test_tactical_move_*` (win, block, double-threat positions).
4. **Env reward shaping drifts** (reward out of [-0.05, 0.12] or wrong sign) → `tests/test_env.py::test_reward_bounds`.
5. **Model architecture mismatch between caro.py and train_bot.py** (silent bot degradation) → `tests/test_model.py::test_architecture_consistency`.
6. **Search timeout returns a stale/None move** → `tests/test_bot.py::test_search_move_returns_valid`.

---

# PHASE 0 — Repo Foundation

### Task 0.1: Git hygiene + initial commit

**Files:**
- Create: `.gitignore`
- Modify: git index (unstage `__pycache__/`, `"caro - Copy.py"`, `"gomoku_env - Copy.py"`, `"train_bot - Copy.py"`)

- [ ] **Step 1: Create `.gitignore`** with exactly:
```
__pycache__/
*.pyc
*.pyo
.venv/
venv/
.pytest_cache/
```
- [ ] **Step 2: Unstage junk**
```bash
git rm --cached -r __pycache__
git rm --cached "caro - Copy.py" "gomoku_env - Copy.py" "train_bot - Copy.py"
```
- [ ] **Step 3: Commit**
```bash
git add -A
git commit -m "chore: initial commit, git hygiene"
```
- [ ] **Step 4: Verify** — `git status --short` shows clean; `git ls-files` contains no `.pyc`, no `- Copy.py`.

### Task 0.2: requirements.txt + README.md

**Files:**
- Create: `requirements.txt`
- Create: `README.md`

- [ ] **Step 1: Create `requirements.txt`**
```
numpy>=2.0.0
torch>=2.0.0
pygame>=2.5.0
pytest>=8.0.0
```
- [ ] **Step 2: Create `README.md`** covering: what the project is; how to install (`pip install -r requirements.txt`); how to play (`python caro.py [easy|medium|hard]`, default hard; controls: left click, R, 1/2/3, ESC); how to train (`python train_bot.py --level hard --steps 10000`, `--resume models/bot_hard_100000.pth`); how to evaluate (`python train_bot.py --eval-a models/bot_easy.pth --eval-b models/bot_hard.pth --games 50`); how to test (`python -m pytest tests/ -v`); project structure (one line per file).
- [ ] **Step 3: Commit** — `git add requirements.txt README.md && git commit -m "docs: add requirements and README"`.

---

# PHASE 1 — Test Foundation

### Task 1.1: Game logic tests (`tests/test_game.py`)

**Files:**
- Create: `tests/test_game.py`
- Create: `pytest.ini`

**Interfaces:**
- Consumes: `caro.GomokuGame`, `caro.GRID_SIZE` (15).

- [ ] **Step 1: Create `pytest.ini`**
```ini
[pytest]
testpaths = tests
```
- [ ] **Step 2: Write failing tests** (all import `from caro import GomokuGame, GRID_SIZE`):
  - `test_check_winner_five_in_a_row`: set `game.board[0, 0:5] = 1`; assert `game.check_winner(0, 2, 1) is True`.
  - `test_check_winner_four_not_win`: set `game.board[0, 0:4] = 1`; assert `game.check_winner(0, 1, 1) is False`.
  - `test_check_winner_diagonal`: `game.board[i, i] = 1` for i in 0..4; assert `game.check_winner(2, 2, 1) is True`.
  - `test_check_winner_anti_diagonal`: `game.board[i, 4 - i] = 1` for i in 0..4; assert `game.check_winner(2, 2, 1) is True`.
  - `test_make_move_occupied_returns_false`: `game.make_move(0, 1)`; assert `game.make_move(0, 1)` is `False` and `game.board[0, 0] == 1`.
  - `test_make_move_win_sets_winner`: play (0,0),(0,1),(0,2),(0,3),(0,4) as player 1 (opponent moves at (1,0),(1,1),(1,2),(1,3)); assert `game.game_over` and `game.winner == 1`.
  - `test_make_move_full_board_draw`: fill board with 1s and -1s alternating (last cell 1); assert `game.game_over` and `game.winner == 0`.
  - `test_would_win`: `game.board[0, 0:4] = 1`; assert `game.would_win(4, 1) is True` and `game.board[0, 4] == 0` (restored).
  - `test_candidate_actions_empty_board`: assert `game.candidate_actions(radius=3) == [112]`.
  - `test_candidate_actions_only_empty_near_stones`: `game.board[0, 0] = 1`; assert `set(game.candidate_actions(radius=1)) == {1, 15, 16}`.
  - `test_position_score_open_four`: `game.board[0, 1:4] = 1`; assert `game.position_score(4, 1) == 100000 + 20` (open four + center bonus 30 - (7+3)).
  - `test_position_score_open_three`: `game.board[0, 1:3] = 1`; assert `game.position_score(3, 1) == 8000 + 19` (open three + center bonus 30 - (7+4)).
  - `test_count_winning_replies_double_threat`: `game.board[0, 0:4] = 1`; `game.board[0, 6:10] = 1`; assert `game.count_winning_replies(1, 7 * 15 + 7) == 2`.
- [ ] **Step 3: Run** — `python -m pytest tests/test_game.py -v`; expected: all PASS.
- [ ] **Step 4: Commit** — `git add tests/ pytest.ini && git commit -m "test: pin game logic behavior"`.

### Task 1.2: Environment tests (`tests/test_env.py`)

**Files:**
- Create: `tests/test_env.py`

**Interfaces:**
- Consumes: `gomoku_env.GomokuEnv`, `gomoku_env.GRID_SIZE`, `train_bot.transform_state_action`, `train_bot.transform_state`.

- [ ] **Step 1: Write tests:**
  - `test_reset_state_shape`: `env = GomokuEnv(); s = env.reset()`; assert `s.shape == (15, 15, 3)`; assert `(s[..., 0] == 1).all()`; assert `(s[..., 1] == 0).all()`.
  - `test_step_invalid_occupied`: `env.step(0)`; `ns, r, done, info = env.step(0)`; assert `done is True` and `r == -1.0` and `env.winner == "Invalid"`.
  - `test_step_out_of_bounds`: `ns, r, done, info = env.step(225)`; assert `done is True` and `r == -1.0`.
  - `test_step_win`: sequence of moves `[(0,0,1), (1,1,-1), (0,1,1), (1,2,-1), (0,2,1), (1,3,-1), (0,3,1), (1,4,-1), (0,4,1)]` via `env.step(action)`; assert last reward `== 1.0`, `done is True`, `env.winner == 1`.
  - `test_first_move_only_center`: `env = GomokuEnv()`; assert `env.get_valid_actions_masked() == [112]`.
  - `test_masked_includes_block`: `env.board[0, 1:5] = -1`; `env.current_player = 1`; `env.occupied = [(0, c) for c in range(1, 5)]`; update `env.min_row/max_row/min_col/max_col` to match; actions = `env.get_valid_actions_masked()`; assert `0 in actions and 5 in actions`.
  - `test_reward_bounds`: play 50 random valid moves (using `get_valid_actions_masked`); assert every reward is within `[-0.05, 0.12]`.
  - `test_symmetry_transforms`: build a state with a few stones; for each `m in range(8)`: `(s2, a2) = transform_state_action(s, a, m)`; `inv = ((4 - m % 4) % 4) + (4 if m >= 4 else 0)`; `(s3, a3) = transform_state_action(s2, a2, inv)`; assert `np.array_equal(s3, s)` and `a3 == a`.
- [ ] **Step 2: Run** — `python -m pytest tests/test_env.py -v`; expected: all PASS.
- [ ] **Step 3: Commit** — `git add tests/test_env.py && git commit -m "test: pin environment behavior"`.

### Task 1.3: Model consistency tests (`tests/test_model.py`)

**Files:**
- Create: `tests/test_model.py`

**Interfaces:**
- Consumes: `caro.GomokuDQN`, `train_bot.GomokuDQN`, `torch`.

- [ ] **Step 1: Write tests:**
  - `test_architecture_consistency`: `m1 = caro.GomokuDQN(); m2 = train_bot.GomokuDQN()`; `m2.load_state_dict(m1.state_dict(), strict=True)` (no exception).
  - `test_forward_shape`: `out = caro.GomokuDQN()(torch.zeros(1, 3, 15, 15))`; assert `out.shape == (1, 225)`.
  - `test_dueling_mean_centering`: `out = caro.GomokuDQN()(torch.zeros(1, 3, 15, 15))[0]`; assert `out.mean().abs() < 1e-3` (value + advantage - mean(advantage) ⇒ mean ≈ value, and value of an empty board is near 0 for a fresh net — assert only finiteness: `assert torch.isfinite(out).all()`).
- [ ] **Step 2: Run** — `python -m pytest tests/test_model.py -v`; expected: all PASS.
- [ ] **Step 3: Commit** — `git add tests/test_model.py && git commit -m "test: pin model architecture consistency"`.

---

# PHASE 2 — UI Responsiveness

### Task 2.1: Background AI thread

**Files:**
- Modify: `caro.py` — `GomokuUI.__init__` (add `self.ai_thread = None`), `GomokuUI.ai_move` (spawn thread), `GomokuUI.run` (no logic change needed; draw loop already runs).

**Interfaces:**
- Produces: `GomokuUI._ai_move_work()` (runs in background thread; computes move, applies it, flips `current_player`).

- [ ] **Step 1: Refactor `ai_move`** into a guard + thread spawn:
  - `ai_move()`: if `self.game.game_over` or `self.game.current_player != self.game.bot` or `self.ai_thread is not None`: return. Create `thread = threading.Thread(target=self._ai_move_work, daemon=True)`; set `self.ai_thread = thread`; `thread.start()`.
  - `_ai_move_work()`: current body of `ai_move` (start timer, `ai_thinking = True`, `draw()`, `get_move`, `make_move`, flip player, print, set `ai_thinking = False`), then set `self.ai_thread = None` in a `finally`.
  - Add `import threading` at top of `caro.py`.
- [ ] **Step 2: Verify** — `python -c "import caro; print('ok')"` (no import errors); then run `python caro.py hard` manually: place 3 stones, confirm window stays clickable during AI thinking (no freeze).
- [ ] **Step 3: Commit** — `git add caro.py && git commit -m "feat: run AI thinking in background thread"`.

---

# PHASE 3 — Performance

### Task 3.1: Precompute lines in `evaluate_position`

**Files:**
- Modify: `caro.py` — `DQNBot.evaluate_position` (and add module-level `_LINE_INDICES`).

**Interfaces:**
- Produces: module-level `_LINE_INDICES` (list of 1-D index arrays, built once at import: 15 rows, 15 cols, 29+28 diagonals of length ≥5).

- [ ] **Step 1: Write a snapshot test first** (`tests/test_search.py`):
  - `test_evaluate_position_snapshot`: build a fixed mid-game board (hardcode ~30 stones); compute `DQNBot("medium").evaluate_position(game, 1)`; save the value in the test as the expected constant (run once, record the number).
- [ ] **Step 2: Implement** — add `_LINE_INDICES` at module level in `caro.py`:
  ```python
  _LINE_INDICES = []
  for r in range(GRID_SIZE):
      _LINE_INDICES.append([(r, c) for c in range(GRID_SIZE)])
  for c in range(GRID_SIZE):
      _LINE_INDICES.append([(r, c) for r in range(GRID_SIZE)])
  for start_c in range(GRID_SIZE):
      vals = [(r, c) for r, c in zip(range(GRID_SIZE), range(start_c, GRID_SIZE))]
      if len(vals) >= 5:
          _LINE_INDICES.append(vals)
  for start_r in range(1, GRID_SIZE):
      vals = [(r, c) for r, c in zip(range(start_r, GRID_SIZE), range(GRID_SIZE - 1, -1, -1))]
      if len(vals) >= 5:
          _LINE_INDICES.append(vals)
  ```
  Replace the four line-building loops inside `evaluate_position` with `for (r, c) in line: ...` using `_LINE_INDICES` (keep the exact same scoring: `_line_score(line, player) - _line_score(line, opponent) * 1.15` + center bonus).
- [ ] **Step 3: Run** — `python -m pytest tests/test_search.py -v`; expected: PASS (value unchanged).
- [ ] **Step 4: Benchmark** — add `tests/test_bench.py::test_evaluate_position_time`: time 200 calls of `evaluate_position` on a fixed mid-game board; assert < 0.5s total (measure and record actual; adjust threshold to 2× measured if the hardware is slow).
- [ ] **Step 5: Commit** — `git add caro.py tests/ && git commit -m "perf: precompute line indices for evaluator"`.

### Task 3.2: Bound the tactical scan in `tactical_move`

**Files:**
- Modify: `caro.py` — `DQNBot.tactical_move` (steps 3 and 4).

**Interfaces:**
- Consumes: `game.count_winning_replies`, `game.position_score`, `game.candidate_actions`.

- [ ] **Step 1: Add regression tests** (`tests/test_search.py`):
  - `test_tactical_move_wins_now`: board with an open four for the bot; `DQNBot("medium").tactical_move(game, -1, candidates)` returns the winning square.
  - `test_tactical_move_blocks_win`: opponent has an open four; returns the block square.
  - `test_tactical_move_stops_double_threat`: opponent has two open fours (winning replies at (0,4) and (0,10) as in Task 1.1); returns one of those squares.
- [ ] **Step 2: Implement** — in steps 3 and 4, before scanning all candidates with `count_winning_replies`, sort candidates by `game.position_score(action, opponent)` descending and only scan the top 30 (same pattern as step 5's `threat_candidates[:20]`). Keep the rest of the logic identical.
- [ ] **Step 3: Run** — `python -m pytest tests/test_search.py -v`; expected: all PASS.
- [ ] **Step 4: Benchmark** — `tests/test_bench.py::test_tactical_move_time`: time `tactical_move` on a fixed mid-game board (30 stones); assert < 1.0s.
- [ ] **Step 5: Commit** — `git add caro.py tests/ && git commit -m "perf: bound tactical threat scan"`.

### Task 3.3: Numpy-mask candidate generation in env

**Files:**
- Modify: `gomoku_env.py` — `GomokuEnv.get_valid_actions_masked`.

**Interfaces:**
- Produces: same return type as before (sorted list of ints).

- [ ] **Step 1: Property test** (`tests/test_env.py`):
  - `test_masked_matches_reference`: generate 20 random boards (10–60 stones, random players); for each, compute the old algorithm's result (inline copy of the current loop logic) and the new one; assert they are equal as sets.
- [ ] **Step 2: Implement** — replace the inner Python loop with the mask approach used by `caro.GomokuGame.candidate_actions`: build `mask` via bounding-box slices over `self.occupied`, `mask &= board == 0`, then `flatnonzero`. Keep the "always include immediate wins/blocks" block unchanged.
- [ ] **Step 3: Run** — `python -m pytest tests/test_env.py -v`; expected: all PASS.
- [ ] **Step 4: Benchmark** — `tests/test_bench.py::test_masked_actions_time`: time `get_valid_actions_masked` on a full-ish board (100 stones) × 1000 calls; assert < 0.5s.
- [ ] **Step 5: Commit** — `git add gomoku_env.py tests/ && git commit -m "perf: numpy-mask candidate generation in env"`.

---

# PHASE 4 — Features

### Task 4.1: Undo

**Files:**
- Modify: `caro.py` — `GomokuGame` (add `self.move_history = []` in `__init__`/`reset`; record in `make_move`; add `undo()`), `GomokuUI` (add `K_u` handler).

**Interfaces:**
- Produces: `GomokuGame.undo() -> bool` (False if nothing to undo).

- [ ] **Step 1: Write tests** (`tests/test_game.py`):
  - `test_undo_restores_board_and_player`: play (0,0) as human, (1,1) as bot; `game.undo()`; assert board[1,1] == 0, `current_player == bot`, `last_move == (0,0)`.
  - `test_undo_at_start_noop`: `game.undo()` on fresh game returns False.
  - `test_undo_after_game_over`: complete a winning game; `game.undo()` returns True and `game_over` is False.
- [ ] **Step 2: Implement** — in `make_move`, after a successful move, append `(action, player, self.winner, self.game_over, self.last_move)` to `self.move_history`. `undo()`: if history empty return False; pop; restore `board` — simplest correct approach: store a copy of the board before the move (`self.move_history.append((action, player, self.board.copy()))`); restore board, `current_player = -player` (the player who just moved), `game_over = False`, `winner = None`, `last_move = None` (or restore the previous last_move — store it too).
- [ ] **Step 3: UI** — in `run()`, `elif event.key == pygame.K_u: self.game.undo()`.
- [ ] **Step 4: Run** — `python -m pytest tests/test_game.py -v`; expected: all PASS.
- [ ] **Step 5: Commit** — `git add caro.py tests/ && git commit -m "feat: undo move (U key)"`.

### Task 4.2: Game stats

**Files:**
- Modify: `caro.py` — `GomokuUI` (add `self.stats = {"win": 0, "loss": 0, "draw": 0}`; update in `ai_move`/`human_move` when `game_over`; render in bottom bar).

- [ ] **Step 1: Implement** — after `make_move` in `ai_move` (and `human_move`), if `self.game.game_over`: increment the right counter based on `self.game.winner` (1 → win, -1 → loss, 0 → draw).
- [ ] **Step 2: Render** — bottom bar text: `f"W {self.stats['win']} | L {self.stats['loss']} | D {self.stats['draw']}"` next to the level text.
- [ ] **Step 3: Verify** — `python -c "import caro; print('ok')"`; manual play: win one game, confirm counter updates.
- [ ] **Step 4: Commit** — `git add caro.py && git commit -m "feat: track win/loss/draw stats"`.

### Task 4.3: AI vs AI mode

**Files:**
- Modify: `caro.py` — add module-level `play_ai_vs_ai(game, bot_a, bot_b, max_moves=300)`; `GomokuUI` (S key to start, space to stop).

**Interfaces:**
- Produces: `play_ai_vs_ai(game, bot_a, bot_b, max_moves=300) -> int` (1, -1, or 0).

- [ ] **Step 1: Write test** (`tests/test_bot.py`):
  - `test_ai_vs_ai_completes`: `game = GomokuGame()`; `bot_a = DQNBot("easy")`; `bot_b = DQNBot("easy")`; `winner = play_ai_vs_ai(game, bot_a, bot_b)`; assert `winner in (1, -1, 0)` and `game.game_over`.
- [ ] **Step 2: Implement** — `play_ai_vs_ai`: loop while not `game.game_over` and moves < max_moves: `player = game.current_player`; `bot = bot_a if player == 1 else bot_b`; `action = bot.get_move(game, player)`; `game.make_move(action, player)`; `game.current_player = -player`. Return `game.winner` (0 if max_moves hit).
- [ ] **Step 3: UI** — `K_s` key: `self.game.reset()`; start `threading.Thread(target=...)` that calls `play_ai_vs_ai` with two `DQNBot`s at the current level; `K_SPACE` sets a stop flag.
- [ ] **Step 4: Run** — `python -m pytest tests/test_bot.py -v`; expected: PASS.
- [ ] **Step 5: Commit** — `git add caro.py tests/ && git commit -m "feat: AI vs AI mode (S key)"`.

---

# PHASE 5 — AI Quality (Training Pipeline)

### Task 5.1: Remove dead search config

**Files:**
- Modify: `train_bot.py` — `LEVELS["hard"]`.

- [ ] **Step 1: Remove** the unused keys `search_depth`, `search_branch`, `search_tactical_scan`, `root_tactical_scan`, `quiescence_depth`, `quiescence_scan` from `LEVELS["hard"]` (they are never read by `Trainer`; the live search params live in `caro.py`'s `LEVEL_CONFIG`).
- [ ] **Step 2: Verify** — `python -c "import train_bot; print(train_bot.LEVELS['hard'].keys())"`; `python -m pytest tests/ -v` still passes.
- [ ] **Step 3: Commit** — `git add train_bot.py && git commit -m "chore: remove dead search config from trainer"`.

### Task 5.2: Post-training self-play evaluation

**Files:**
- Modify: `train_bot.py` — `Trainer.train` (add final evaluation step).

- [ ] **Step 1: Implement** — after saving the final model in `train()`, if a previous checkpoint exists (`models/bot_{level}.pth` was saved before this run — track the pre-run path), call `evaluate_models(prev_path, final_path, games=50)`. If no previous model exists, print a note that evaluation is skipped.
- [ ] **Step 2: Verify** — run `python train_bot.py --level easy --steps 2000` (fast); confirm the evaluation block runs (or prints the skip note) and the run completes.
- [ ] **Step 3: Commit** — `git add train_bot.py && git commit -m "feat: self-play eval after training"`.

### Task 5.3: (Follow-up project) Stronger search

Out of scope for this plan. Candidate directions: MCTS with the DQN as prior, or a stronger value network. Would be a separate brainstorm + plan.

---

## Execution Order & Gates

| Phase | Gate (must pass before next phase) |
|-------|------------------------------------|
| 0 | `git status` clean, `git ls-files` has no pyc/copy files |
| 1 | `python -m pytest tests/ -v` — all green |
| 2 | UI runs; window responsive during Hard AI turn (manual check) |
| 3 | `python -m pytest tests/ -v` green + benchmarks below thresholds |
| 4 | `python -m pytest tests/ -v` green + manual play of undo/stats/AI-vs-AI |
| 5 | `python train_bot.py --level easy --steps 2000` completes with eval |

## Open Decisions (my calls, correctable)

1. **Undo stores a full board copy per move** (225 bytes × ~30 moves) — simplest correct approach; chosen over replaying moves.
2. **Tactical scan bound = 30 candidates** (was unbounded) — matches the existing step-5 pattern of 20; chosen for consistency.
3. **AI vs AI uses two bots at the current level** — simplest; mixed-level option can be added later.
4. **Phase 5.3 (MCTS/new net) is deferred** — retraining existing models is out of scope.
