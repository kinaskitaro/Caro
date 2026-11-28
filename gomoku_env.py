import numpy as np
import pygame


# ============================================================
# CONFIG
# ============================================================

GRID_SIZE = 15
CELL_SIZE = 40
BOARD_OFFSET = 20

BOARD_SIZE = GRID_SIZE * GRID_SIZE
CENTER = GRID_SIZE // 2


# ============================================================
# GOMOKU ENVIRONMENT
# ============================================================

class GomokuEnv:
    """
    Fast Gomoku 15x15 environment.

    Rules:
        - Player 1 and -1 alternate.
        - Five or more in a row wins.
        - State is always relative to current_player:
            channel 0 = empty
            channel 1 = current player's stones
            channel 2 = opponent's stones

    Important for zero-sum DQN:
        reward belongs to the player who just moved.
        next_state is from the opponent's perspective.

    Therefore:
        target = reward - gamma * Q(next_state)

    The environment is designed for:
        - self-play
        - DQN
        - Double DQN
        - N-step learning
        - prioritized replay
        - symmetry augmentation
    """

    # Four fundamental directions.
    DIRECTIONS = (
        (0, 1),     # horizontal
        (1, 0),     # vertical
        (1, 1),     # diagonal \
        (1, -1),    # diagonal /
    )

    def __init__(self):
        self.rng = np.random.default_rng()
        self.reset()

    # ========================================================
    # RESET
    # ========================================================

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.board = np.zeros(
            (GRID_SIZE, GRID_SIZE),
            dtype=np.int8,
        )

        self.current_player = 1
        self.game_over = False
        self.winner = None
        self.last_move = None

        # Cached occupied coordinates.
        self.occupied = []

        # Cached bounding box.
        self.min_row = GRID_SIZE
        self.max_row = -1
        self.min_col = GRID_SIZE
        self.max_col = -1

        return self._get_state()

    # ========================================================
    # STATE
    # ========================================================

    def _get_state(self):
        """
        Return current-player-relative state.

        Shape:
            (15, 15, 3)

        Channels:
            0 = empty
            1 = current player
            2 = opponent
        """

        player = self.current_player
        opponent = -player

        state = np.empty(
            (GRID_SIZE, GRID_SIZE, 3),
            dtype=np.float32,
        )

        state[..., 0] = (
            self.board == 0
        )

        state[..., 1] = (
            self.board == player
        )

        state[..., 2] = (
            self.board == opponent
        )

        return state

    # ========================================================
    # STEP
    # ========================================================

    def step(self, action):
        """
        Execute one move.

        Returns:
            next_state,
            reward,
            done,
            info
        """

        action = int(action)

        # ----------------------------------------------------
        # Convert action -> row / col
        # ----------------------------------------------------

        row = action // GRID_SIZE
        col = action % GRID_SIZE

        # ----------------------------------------------------
        # Invalid: outside board
        # ----------------------------------------------------

        if not (
            0 <= row < GRID_SIZE
            and 0 <= col < GRID_SIZE
        ):
            self.game_over = True
            self.winner = "Invalid"

            return (
                self._get_state(),
                -1.0,
                True,
                "Invalid: Out of bounds",
            )

        # ----------------------------------------------------
        # Invalid: occupied
        # ----------------------------------------------------

        if self.board[row, col] != 0:
            self.game_over = True
            self.winner = "Invalid"

            return (
                self._get_state(),
                -1.0,
                True,
                "Invalid: Already occupied",
            )

        player = self.current_player
        opponent = -player

        # ----------------------------------------------------
        # Tactical information BEFORE move
        #
        # We only need to evaluate the played location.
        # The queried point is treated as empty.
        # ----------------------------------------------------

        opponent_threat_before = (
            self._empty_position_threat_score(
                row,
                col,
                opponent,
            )
        )

        # ----------------------------------------------------
        # Place stone
        # ----------------------------------------------------

        self.board[row, col] = player
        self.last_move = (row, col)

        self.occupied.append((row, col))

        # Update cached bounding box.
        if row < self.min_row:
            self.min_row = row

        if row > self.max_row:
            self.max_row = row

        if col < self.min_col:
            self.min_col = col

        if col > self.max_col:
            self.max_col = col

        # ----------------------------------------------------
        # WIN
        # ----------------------------------------------------

        if self._check_winner(row, col, player):
            self.game_over = True
            self.winner = player

            return (
                self._get_state(),
                1.0,
                True,
                None,
            )

        # ----------------------------------------------------
        # DRAW
        # ----------------------------------------------------

        if len(self.occupied) >= BOARD_SIZE:
            self.game_over = True
            self.winner = "Draw"

            return (
                self._get_state(),
                0.0,
                True,
                None,
            )

        # ----------------------------------------------------
        # Tactical reward
        # ----------------------------------------------------

        own_score = self._local_threat_score(
            row,
            col,
            player,
            hypothetical_empty=False,
        )

        opponent_threat_after = (
            self._empty_position_threat_score(
                row,
                col,
                opponent,
            )
        )

        reward = self._get_intermediate_reward(
            own_score=own_score,
            opponent_threat_before=opponent_threat_before,
            opponent_threat_after=opponent_threat_after,
            row=row,
            col=col,
            player=player,
        )

        # ----------------------------------------------------
        # Switch perspective
        # ----------------------------------------------------

        self.current_player = opponent

        return (
            self._get_state(),
            reward,
            False,
            None,
        )

    # ========================================================
    # COUNT DIRECTION
    # ========================================================

    def _count_direction(
        self,
        row,
        col,
        dr,
        dc,
        player,
    ):
        """
        Count consecutive stones starting next to (row, col).
        """

        count = 0

        r = row + dr
        c = col + dc

        board = self.board

        while (
            0 <= r < GRID_SIZE
            and 0 <= c < GRID_SIZE
            and board[r, c] == player
        ):
            count += 1

            r += dr
            c += dc

        return count

    # ========================================================
    # WIN DETECTION
    # ========================================================

    def _check_winner(
        self,
        row,
        col,
        player,
    ):
        """
        Check whether the move at (row, col) creates
        five or more consecutive stones.
        """

        for dr, dc in self.DIRECTIONS:
            total = (
                1
                + self._count_direction(
                    row,
                    col,
                    dr,
                    dc,
                    player,
                )
                + self._count_direction(
                    row,
                    col,
                    -dr,
                    -dc,
                    player,
                )
            )

            if total >= 5:
                return True

        return False

    # ========================================================
    # LINE INFO
    # ========================================================

    def _line_info(
        self,
        row,
        col,
        dr,
        dc,
        player,
    ):
        """
        Analyze the contiguous line containing (row, col).

        Returns:
            count,
            open_ends

        open_ends:
            0 = blocked both sides
            1 = one open side
            2 = both sides open
        """

        if self.board[row, col] != player:
            return 0, 0

        board = self.board

        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        forward = 0

        r = row + dr
        c = col + dc

        while (
            0 <= r < GRID_SIZE
            and 0 <= c < GRID_SIZE
            and board[r, c] == player
        ):
            forward += 1

            r += dr
            c += dc

        forward_open = (
            0 <= r < GRID_SIZE
            and 0 <= c < GRID_SIZE
            and board[r, c] == 0
        )

        # ----------------------------------------------------
        # Backward
        # ----------------------------------------------------

        backward = 0

        r = row - dr
        c = col - dc

        while (
            0 <= r < GRID_SIZE
            and 0 <= c < GRID_SIZE
            and board[r, c] == player
        ):
            backward += 1

            r -= dr
            c -= dc

        backward_open = (
            0 <= r < GRID_SIZE
            and 0 <= c < GRID_SIZE
            and board[r, c] == 0
        )

        count = 1 + forward + backward

        open_ends = (
            int(forward_open)
            + int(backward_open)
        )

        return count, open_ends

    # ========================================================
    # PATTERN SCORE
    # ========================================================

    def _pattern_score(
        self,
        count,
        open_ends,
    ):
        """
        Conservative tactical reward.

        Terminal win is handled separately with +1.

        These values are intentionally much smaller than +1
        so the agent cannot easily exploit reward shaping.
        """

        # ----------------------------------------------------
        # Five
        # ----------------------------------------------------

        if count >= 5:
            return 1.0

        # ----------------------------------------------------
        # Four
        # ----------------------------------------------------

        if count == 4:
            if open_ends == 2:
                return 0.08

            if open_ends == 1:
                return 0.035

            return 0.0

        # ----------------------------------------------------
        # Three
        # ----------------------------------------------------

        if count == 3:
            if open_ends == 2:
                return 0.025

            if open_ends == 1:
                return 0.008

            return 0.0

        # ----------------------------------------------------
        # Two
        # ----------------------------------------------------

        if count == 2:
            if open_ends == 2:
                return 0.005

            if open_ends == 1:
                return 0.001

            return 0.0

        return 0.0

    # ========================================================
    # LOCAL THREAT SCORE
    # ========================================================

    def _local_threat_score(
        self,
        row,
        col,
        player,
        hypothetical_empty=False,
    ):
        """
        Evaluate tactical strength around one position.

        If hypothetical_empty=True:
            treat the queried location as empty and evaluate
            how dangerous it would be for player.

        If False:
            the cell must contain player.
        """

        if hypothetical_empty:
            return self._empty_position_threat_score(
                row,
                col,
                player,
            )

        if self.board[row, col] != player:
            return 0.0

        score = 0.0

        for dr, dc in self.DIRECTIONS:
            count, open_ends = self._line_info(
                row,
                col,
                dr,
                dc,
                player,
            )

            score += self._pattern_score(
                count,
                open_ends,
            )

        return float(score)

    # ========================================================
    # EMPTY POSITION THREAT
    # ========================================================

    def _empty_position_threat_score(
        self,
        row,
        col,
        player,
    ):
        """
        Evaluate how dangerous an empty point is for player.

        The point is temporarily occupied and restored immediately.
        """

        if self.board[row, col] != 0:
            return 0.0

        # Temporary placement.
        self.board[row, col] = player

        # Immediate win.
        if self._check_winner(
            row,
            col,
            player,
        ):
            self.board[row, col] = 0
            return 1.0

        score = 0.0

        for dr, dc in self.DIRECTIONS:
            count, open_ends = self._line_info(
                row,
                col,
                dr,
                dc,
                player,
            )

            score += self._pattern_score(
                count,
                open_ends,
            )

        # Restore.
        self.board[row, col] = 0

        return float(score)

    # ========================================================
    # REWARD SHAPING
    # ========================================================

    def _get_intermediate_reward(
        self,
        own_score,
        opponent_threat_before,
        opponent_threat_after,
        row,
        col,
        player,
    ):
        """
        Conservative reward shaping.

        WIN:
            +1.0

        DRAW:
             0.0

        Intermediate reward:
            small tactical guidance only.

        The goal is to help early learning without allowing
        reward shaping to dominate actual game outcome.
        """

        reward = 0.0

        # ----------------------------------------------------
        # Own tactical improvement
        #
        # Keep this deliberately small.
        # ----------------------------------------------------

        reward += min(
            own_score * 0.45,
            0.10,
        )

        # ----------------------------------------------------
        # Blocking reward
        # ----------------------------------------------------

        threat_reduction = (
            opponent_threat_before
            - opponent_threat_after
        )

        if threat_reduction > 0:
            reward += min(
                threat_reduction * 0.30,
                0.06,
            )

        # ----------------------------------------------------
        # Penalize opening opponent threats
        # ----------------------------------------------------

        threat_increase = (
            opponent_threat_after
            - opponent_threat_before
        )

        if threat_increase > 0:
            reward -= min(
                threat_increase * 0.20,
                0.04,
            )

        # ----------------------------------------------------
        # Very mild center preference
        #
        # Only meaningful in early/mid game.
        # ----------------------------------------------------

        if len(self.occupied) <= 8:
            center_distance = max(
                abs(row - CENTER),
                abs(col - CENTER),
            )

            center_bonus = max(
                0.0,
                0.0025 * (4.0 - center_distance),
            )

            reward += min(
                center_bonus,
                0.005,
            )

        return float(
            np.clip(
                reward,
                -0.05,
                0.12,
            )
        )

    # ========================================================
    # ALL VALID ACTIONS
    # ========================================================

    def get_valid_actions(self):
        """
        Return every empty board position.
        """

        empty = np.flatnonzero(
            self.board.reshape(-1) == 0
        )

        return empty.astype(
            np.int64
        ).tolist()

    # ========================================================
    # IMMEDIATE WIN CHECK
    # ========================================================

    def _is_immediate_win(
        self,
        row,
        col,
        player,
    ):
        """
        Check whether player wins by playing at (row, col).
        """

        if self.board[row, col] != 0:
            return False

        self.board[row, col] = player

        won = self._check_winner(
            row,
            col,
            player,
        )

        self.board[row, col] = 0

        return won

    # ========================================================
    # MASKED ACTIONS
    # ========================================================

    def get_valid_actions_masked(
        self,
        action_radius=3,
    ):
        """
        Generate a compact candidate set.

        First move:
            center only.

        Later:
            empty cells within Chebyshev distance of any
            existing stone.

        Additionally ALWAYS includes:
            - own immediate wins
            - opponent immediate blocks

        This makes radius pruning much safer.
        """

        # ----------------------------------------------------
        # First move
        # ----------------------------------------------------

        if not self.occupied:
            return [
                CENTER * GRID_SIZE + CENTER
            ]

        radius = max(
            1,
            int(action_radius),
        )

        candidates = set()

        # ----------------------------------------------------
        # FAST nearby search
        #
        # Instead of:
        #
        #   225 cells × occupied stones
        #
        # use bounding boxes around occupied stones.
        # ----------------------------------------------------

        board = self.board

        min_r = max(
            0,
            self.min_row - radius,
        )

        max_r = min(
            GRID_SIZE - 1,
            self.max_row + radius,
        )

        min_c = max(
            0,
            self.min_col - radius,
        )

        max_c = min(
            GRID_SIZE - 1,
            self.max_col + radius,
        )

        occupied = self.occupied

        for r in range(
            min_r,
            max_r + 1,
        ):
            for c in range(
                min_c,
                max_c + 1,
            ):
                if board[r, c] != 0:
                    continue

                # Check whether this point is close enough
                # to at least one existing stone.

                for other_r, other_c in occupied:
                    if (
                        abs(other_r - r) <= radius
                        and
                        abs(other_c - c) <= radius
                    ):
                        candidates.add(
                            r * GRID_SIZE + c
                        )
                        break

        # ----------------------------------------------------
        # ALWAYS add tactical moves
        #
        # We scan the entire board because a critical
        # immediate win/block must never be hidden by radius.
        # ----------------------------------------------------

        player = self.current_player
        opponent = -player

        own_wins = []
        opponent_blocks = []

        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if board[r, c] != 0:
                    continue

                action = (
                    r * GRID_SIZE + c
                )

                # --------------------------------------------
                # Own immediate win
                # --------------------------------------------

                board[r, c] = player

                own_win = self._check_winner(
                    r,
                    c,
                    player,
                )

                board[r, c] = 0

                if own_win:
                    own_wins.append(action)
                    continue

                # --------------------------------------------
                # Opponent immediate win
                # --------------------------------------------

                board[r, c] = opponent

                opponent_win = self._check_winner(
                    r,
                    c,
                    opponent,
                )

                board[r, c] = 0

                if opponent_win:
                    opponent_blocks.append(action)

        # ----------------------------------------------------
        # Critical moves first conceptually.
        #
        # Set is sorted at the end for deterministic behavior.
        # ----------------------------------------------------

        candidates.update(own_wins)
        candidates.update(opponent_blocks)

        # ----------------------------------------------------
        # Safety fallback
        # ----------------------------------------------------

        if not candidates:
            return self.get_valid_actions()

        return sorted(candidates)

    # ========================================================
    # RENDER
    # ========================================================

    def render(self):
        """
        Render the board with pygame.

        This should NOT be called during training.
        """

        screen = pygame.display.set_mode(
            (
                GRID_SIZE * CELL_SIZE
                + BOARD_OFFSET * 2,
                GRID_SIZE * CELL_SIZE
                + BOARD_OFFSET * 2,
            )
        )

        pygame.display.set_caption(
            "Gomoku"
        )

        # ----------------------------------------------------
        # Background
        # ----------------------------------------------------

        screen.fill(
            (28, 170, 156)
        )

        # ----------------------------------------------------
        # Grid
        # ----------------------------------------------------

        for i in range(
            GRID_SIZE + 1
        ):
            x = (
                BOARD_OFFSET
                + i * CELL_SIZE
            )

            y = (
                BOARD_OFFSET
                + i * CELL_SIZE
            )

            pygame.draw.line(
                screen,
                (23, 145, 139),
                (
                    x,
                    BOARD_OFFSET,
                ),
                (
                    x,
                    BOARD_OFFSET
                    + GRID_SIZE * CELL_SIZE,
                ),
                2,
            )

            pygame.draw.line(
                screen,
                (23, 145, 139),
                (
                    BOARD_OFFSET,
                    y,
                ),
                (
                    BOARD_OFFSET
                    + GRID_SIZE * CELL_SIZE,
                    y,
                ),
                2,
            )

        # ----------------------------------------------------
        # Star points
        # ----------------------------------------------------

        hoshi = (
            (3, 3),
            (3, 11),
            (7, 7),
            (11, 3),
            (11, 11),
        )

        for r, c in hoshi:
            cx = (
                BOARD_OFFSET
                + c * CELL_SIZE
                + CELL_SIZE // 2
            )

            cy = (
                BOARD_OFFSET
                + r * CELL_SIZE
                + CELL_SIZE // 2
            )

            pygame.draw.circle(
                screen,
                (23, 145, 139),
                (cx, cy),
                4,
            )

        # ----------------------------------------------------
        # Pieces
        # ----------------------------------------------------

        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):

                cx = (
                    BOARD_OFFSET
                    + c * CELL_SIZE
                    + CELL_SIZE // 2
                )

                cy = (
                    BOARD_OFFSET
                    + r * CELL_SIZE
                    + CELL_SIZE // 2
                )

                value = self.board[r, c]

                # --------------------------------------------
                # Player 1 = X
                # --------------------------------------------

                if value == 1:

                    pygame.draw.line(
                        screen,
                        (66, 66, 66),
                        (
                            cx - 10,
                            cy - 10,
                        ),
                        (
                            cx + 10,
                            cy + 10,
                        ),
                        3,
                    )

                    pygame.draw.line(
                        screen,
                        (66, 66, 66),
                        (
                            cx + 10,
                            cy - 10,
                        ),
                        (
                            cx - 10,
                            cy + 10,
                        ),
                        3,
                    )

                # --------------------------------------------
                # Player -1 = O
                # --------------------------------------------

                elif value == -1:

                    pygame.draw.circle(
                        screen,
                        (239, 239, 239),
                        (cx, cy),
                        10,
                        2,
                    )

        # ----------------------------------------------------
        # Highlight last move
        # ----------------------------------------------------

        if self.last_move is not None:
            r, c = self.last_move

            cx = (
                BOARD_OFFSET
                + c * CELL_SIZE
                + CELL_SIZE // 2
            )

            cy = (
                BOARD_OFFSET
                + r * CELL_SIZE
                + CELL_SIZE // 2
            )

            pygame.draw.circle(
                screen,
                (255, 210, 0),
                (cx, cy),
                4,
            )

        # ----------------------------------------------------
        # Winner
        # ----------------------------------------------------

        if self.game_over:

            font = pygame.font.SysFont(
                "Arial",
                40,
                bold=True,
            )

            if self.winner == "Draw":
                text = "Draw"

            elif self.winner == "Invalid":
                text = "Invalid"

            else:
                text = (
                    f"Player {self.winner} wins"
                )

            surf = font.render(
                text,
                True,
                (255, 255, 255),
            )

            screen.blit(
                surf,
                (
                    (
                        GRID_SIZE * CELL_SIZE
                        + BOARD_OFFSET * 2
                        - surf.get_width()
                    ) // 2,
                    50,
                ),
            )

        pygame.display.flip()

        return screen

    # ========================================================
    # PRINT BOARD
    # ========================================================

    def print_board(self):
        """
        Print ASCII board to terminal.
        """

        symbols = {
            1: "X",
            -1: "O",
            0: ".",
        }

        print(
            "   "
            + " ".join(
                f"{c:>2}"
                for c in range(GRID_SIZE)
            )
        )

        for r in range(GRID_SIZE):

            row_str = (
                f"{r:>2} "
                + " ".join(
                    symbols.get(
                        int(self.board[r, c]),
                        "?",
                    )
                    for c in range(GRID_SIZE)
                )
            )

            print(row_str)