"""Tests for the AI vs AI mode (caro.py).

``play_ai_vs_ai`` drives two bots against each other until the game ends
(a win or a full-board draw) or ``max_moves`` is reached.
"""

from caro import DQNBot, GomokuGame, play_ai_vs_ai


def test_ai_vs_ai_completes():
    game = GomokuGame()
    bot_a = DQNBot("easy")
    bot_b = DQNBot("easy")
    winner = play_ai_vs_ai(game, bot_a, bot_b)
    assert winner in (1, -1, 0)
    assert game.game_over
