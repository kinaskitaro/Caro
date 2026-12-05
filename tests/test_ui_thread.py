"""Tests for AI-move concurrency guards in GomokuUI.

The background AI thread applies moves while the run() loop may still process
input events; clicks and game-mutating keys must be ignored while any AI work
is in flight (normal AI move or AI vs AI simulation).
"""

import numpy as np
import pygame

from caro import GomokuGame, GomokuUI


def _bare_ui():
    ui = GomokuUI.__new__(GomokuUI)
    ui.running = True
    ui.level = "easy"
    ui.game = GomokuGame()
    ui.stats = {"win": 0, "loss": 0, "draw": 0}
    ui.ai_thread = None
    ui.ai_vs_ai_running = False
    ui.ai_vs_ai_stop = False
    ui.ai_vs_ai_thread = None
    return ui


def test_ai_thread_single_move():
    # Plan Review Focus #2 — a click during AI thinking must not apply a move
    ui = _bare_ui()
    ui.game.current_player = -1  # bot's turn (thread in flight)
    ui.ai_thread = object()  # fake in-flight thread
    board0 = ui.game.board.copy()
    hist0 = len(ui.game.move_history)

    # valid in-board coordinate so the guard (not bounds) decides
    x, y = ui.cell_center(7, 7)
    ui.human_move((x, y))

    assert (ui.game.board == board0).all()
    assert len(ui.game.move_history) == hist0


def test_click_ignored_during_ai_vs_ai():
    # The simulation alternates current_player between 1 and -1; when it is
    # bot_a's (human-side) turn, a click must not place an illegal stone.
    ui = _bare_ui()
    ui.game.current_player = 1
    ui.ai_vs_ai_running = True
    board0 = ui.game.board.copy()
    hist0 = len(ui.game.move_history)

    # valid in-board coordinate so the guard (not bounds) decides
    x, y = ui.cell_center(7, 7)
    ui.human_move((x, y))

    assert (ui.game.board == board0).all()
    assert len(ui.game.move_history) == hist0


def test_undo_ignored_during_ai_thinking():
    ui = _bare_ui()
    ui.game.make_move(7 * 15 + 7, 1)
    board0 = ui.game.board.copy()
    hist0 = len(ui.game.move_history)
    ui.ai_thread = object()

    ui.handle_key(pygame.K_u)

    assert (ui.game.board == board0).all()
    assert len(ui.game.move_history) == hist0


def test_restart_ignored_during_ai_thinking():
    ui = _bare_ui()
    ui.game.make_move(7 * 15 + 7, 1)
    board0 = ui.game.board.copy()
    ui.ai_thread = object()

    ui.handle_key(pygame.K_r)

    assert (ui.game.board == board0).all()  # not reset mid-computation


def test_level_switch_ignored_during_ai_thinking():
    ui = _bare_ui()
    ui.bot = "SENTINEL"  # must survive the key (guard fires before bot recreation)
    ui.game.make_move(7 * 15 + 7, 1)
    ui.ai_thread = object()

    ui.handle_key(pygame.K_2)

    assert ui.bot == "SENTINEL"
    assert ui.level == "easy"


def test_s_ignored_when_ai_thinking():
    ui = _bare_ui()
    ui.game.make_move(7 * 15 + 7, 1)
    board0 = ui.game.board.copy()
    ui.ai_thread = object()

    ui.handle_key(pygame.K_s)

    assert not ui.ai_vs_ai_running
    assert (ui.game.board == board0).all()  # no reset started the simulation


def test_esc_stops_ai_vs_ai():
    ui = _bare_ui()

    ui.handle_key(pygame.K_ESCAPE)

    assert not ui.running
    assert ui.ai_vs_ai_stop
