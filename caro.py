import os

import sys

import time

import threading

import random

from typing import Optional

import numpy as np

import pygame

import torch

import torch.nn as nn

import torch.nn.functional as F





# ================================================================*

# CONFIG*

# ================================================================*

GRID_SIZE = 15

CELL_SIZE = 40

BOARD_OFFSET = 20

WINDOW_SIZE = (

    GRID_SIZE * CELL_SIZE

    + BOARD_OFFSET * 2

)

MODEL_DIR = "models"

DEVICE = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"

)





# ================================================================*

# LINE INDICES*

#* Precomputed once at import time. ``evaluate_position`` scores every line of*
#* length >= 5 in all 4 directions (rows, columns, and both diagonal*
#* directions). Building these coordinate lists per call was the slow part of*
#* the evaluator, so they are cached here. This must cover exactly the same*
#* lines the previous inline loops built (72 lines total).*

# ================================================================*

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
    vals = [(r, c) for r, c in zip(range(start_r, GRID_SIZE), range(GRID_SIZE))]
    if len(vals) >= 5:
        _LINE_INDICES.append(vals)

for start_c in range(GRID_SIZE):
    vals = [(r, c) for r, c in zip(range(GRID_SIZE), range(start_c, -1, -1))]
    if len(vals) >= 5:
        _LINE_INDICES.append(vals)

for start_r in range(1, GRID_SIZE):
    vals = [(r, c) for r, c in zip(range(start_r, GRID_SIZE), range(GRID_SIZE - 1, -1, -1))]
    if len(vals) >= 5:
        _LINE_INDICES.append(vals)


# ================================================================*

# COLORS*

# ================================================================*

BOARD_COLOR = (28, 170, 156)

GRID_COLOR = (23, 145, 139)

BLACK_COLOR = (66, 66, 66)

WHITE_COLOR = (239, 239, 239)

TEXT_COLOR = (255, 255, 255)

HIGHLIGHT_COLOR = (255, 220, 80)





# ================================================================*

# MODEL*

#*

# IMPORTANT:*

# This architecture MUST match train_bot.py exactly.*

# ================================================================*

class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.conv1 = nn.Conv2d(

            channels,

            channels,

            kernel_size=3,

            padding=1,

            bias=False,

        )

        self.bn1 = nn.BatchNorm2d(

            channels

        )

        self.conv2 = nn.Conv2d(

            channels,

            channels,

            kernel_size=3,

            padding=1,

            bias=False,

        )

        self.bn2 = nn.BatchNorm2d(

            channels

        )

    def forward(self, x):

        residual = x

        x = self.conv1(x)

        x = self.bn1(x)

        x = F.relu(

            x,

            inplace=True,

        )

        x = self.conv2(x)

        x = self.bn2(x)

        x = x + residual

        return F.relu(

            x,

            inplace=True,

        )





class GomokuDQN(nn.Module):

    def __init__(self):

        super().__init__()

        # --------------------------------------------------------*

        # Stem*

        # --------------------------------------------------------*

        self.stem = nn.Sequential(

            nn.Conv2d(

                3,

                96,

                kernel_size=3,

                padding=1,

                bias=False,

            ),

            nn.BatchNorm2d(96),

            nn.ReLU(inplace=True),

        )

        # --------------------------------------------------------*

        # Residual blocks*

        # --------------------------------------------------------*

        self.residual_blocks = nn.Sequential(

            ResidualBlock(96),

            ResidualBlock(96),

            ResidualBlock(96),

            ResidualBlock(96),

            ResidualBlock(96),

            ResidualBlock(96),

        )

        # --------------------------------------------------------*

        # Trunk*

        # --------------------------------------------------------*

        self.trunk = nn.Sequential(

            nn.Conv2d(

                96,

                64,

                kernel_size=3,

                padding=1,

                bias=False,

            ),

            nn.BatchNorm2d(64),

            nn.ReLU(inplace=True),

        )

        # --------------------------------------------------------*

        # Value branch*

        # --------------------------------------------------------*

        self.value_conv = nn.Conv2d(

            64,

            32,

            kernel_size=1,

        )

        self.value_fc = nn.Sequential(

            nn.Linear(

                32 * GRID_SIZE * GRID_SIZE,

                256,

            ),

            nn.ReLU(inplace=True),

            nn.Linear(

                256,

                1,

            ),

        )

        # --------------------------------------------------------*

        # Advantage branch*

        # --------------------------------------------------------*

        self.advantage_conv = nn.Conv2d(

            64,

            32,

            kernel_size=1,

        )

        self.advantage_fc = nn.Sequential(

            nn.Linear(

                32 * GRID_SIZE * GRID_SIZE,

                256,

            ),

            nn.ReLU(inplace=True),

            nn.Linear(

                256,

                GRID_SIZE * GRID_SIZE,

            ),

        )

    def forward(self, x):

        x = self.stem(x)

        x = self.residual_blocks(x)

        x = self.trunk(x)

        # --------------------------------------------------------*

        # Value*

        # --------------------------------------------------------*

        value = self.value_conv(x)

        value = value.flatten(1)

        value = self.value_fc(value)

        # --------------------------------------------------------*

        # Advantage*

        # --------------------------------------------------------*

        advantage = self.advantage_conv(x)

        advantage = advantage.flatten(1)

        advantage = self.advantage_fc(advantage)

        # --------------------------------------------------------*

        # Dueling DQN*

        # --------------------------------------------------------*

        return (

            value

            + advantage

            - advantage.mean(

                dim=1,

                keepdim=True,

            )

        )





# ================================================================*

# LEVEL CONFIG*

# ================================================================*

LEVEL_CONFIG = {

    "easy": {

        "random_probability": 0.45,

        "radius": 2,

        "top_k": 3,

        "search": False,

        "threat_search": False,

    },

    "medium": {

        "random_probability": 0.10,

        "radius": 3,

        "top_k": 8,

        "search": True,

        "threat_search": True,

        "search_depth": 3,

        "search_branch": 8,

        "search_tactical_scan": 14,

    },

    "hard": {
        "random_probability": 0.02,
        "radius": 3,
        "top_k": 12,
        "search": True,
        "threat_search": True,
        "search_depth": 4,
        "quiescence_depth": 2,
        "search_branch": 8,
        "search_tactical_scan": 10,
        "root_tactical_scan": 10,
        "quiescence_scan": 6,
        "search_time_limit": 1.50,
        "search_node_limit": 18000,
    },

}





# ================================================================*

# GAME*

# ================================================================*

class GomokuGame:

    def __init__(self):

        self.board = np.zeros(

            (

                GRID_SIZE,

                GRID_SIZE,

            ),

            dtype=np.int8,

        )

        # Human = 1*

        # Bot   = -1*

        self.human = 1

        self.bot = -1

        self.current_player = self.human

        self.game_over = False

        self.winner = None

        self.last_move = None

        self.ai_thinking = False

        self.move_history = []

    # ============================================================*

    # RESET*

    # ============================================================*

    def reset(self):

        self.board.fill(0)

        self.current_player = self.human

        self.game_over = False

        self.winner = None

        self.last_move = None

        self.ai_thinking = False

        self.move_history = []

    # ============================================================*

    # VALID ACTIONS*

    # ============================================================*

    def valid_actions(self):

        empty = np.flatnonzero(

            self.board.reshape(-1) == 0

        )

        return [

            int(x)

            for x in empty

        ]

    # ============================================================*

    # LINE INFO*

    # ============================================================*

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

        # Forward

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

        # Backward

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

    def candidate_actions(

        self,

        radius=3,

    ):
        """Return empty cells inside a Chebyshev radius of any stone.

        This replaces the old O(empty_cells * occupied_stones) scan with
        a small NumPy mask. Search calls this function thousands of times,
        so this is one of the biggest speedups in the whole engine.
        """
        board = self.board
        occupied = np.argwhere(board != 0)

        if len(occupied) == 0:
            center = GRID_SIZE // 2
            return [center * GRID_SIZE + center]

        radius = max(1, int(radius))
        mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)

        for rr, cc in occupied:
            r = int(rr)
            c = int(cc)
            r0 = max(0, r - radius)
            r1 = min(GRID_SIZE, r + radius + 1)
            c0 = max(0, c - radius)
            c1 = min(GRID_SIZE, c + radius + 1)
            mask[r0:r1, c0:c1] = True

        mask &= board == 0
        actions = np.flatnonzero(mask.reshape(-1))

        if len(actions) == 0:
            return self.valid_actions()

        return [int(action) for action in actions]

    # ============================================================*

    # WIN*

    # ============================================================*

    def count_direction(

        self,

        row,

        col,

        dr,

        dc,

        player,

    ):

        count = 0

        r = row + dr

        c = col + dc

        while (

            0 <= r < GRID_SIZE

            and

            0 <= c < GRID_SIZE

            and

            self.board[r, c] == player

        ):

            count += 1

            r += dr

            c += dc

        return count

    def check_winner(

        self,

        row,

        col,

        player,

    ):

        directions = [

            (0, 1),

            (1, 0),

            (1, 1),

            (1, -1),

        ]

        for dr, dc in directions:

            total = (

                1

                + self.count_direction(

                    row,

                    col,

                    dr,

                    dc,

                    player,

                )

                + self.count_direction(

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

    def would_win(

        self,

        action,

        player,

    ):

        row = action // GRID_SIZE

        col = action % GRID_SIZE

        if self.board[row, col] != 0:

            return False

        self.board[row, col] = player

        result = self.check_winner(

            row,

            col,

            player,

        )

        self.board[row, col] = 0

        return result

    # ============================================================*

    # PLACE*

    # ============================================================*

    def make_move(

        self,

        action,

        player,

    ):

        row = action // GRID_SIZE

        col = action % GRID_SIZE

        if self.board[row, col] != 0:

            return False

        # Store the board and last_move before this move so undo can restore them.
        self.move_history.append(

            (

                action,

                player,

                self.board.copy(),

                self.last_move,

            )

        )

        self.board[row, col] = player

        self.last_move = (

            row,

            col,

        )

        if self.check_winner(

            row,

            col,

            player,

        ):

            self.game_over = True

            self.winner = player

        elif not np.any(

            self.board == 0

        ):

            self.game_over = True

            self.winner = 0

        return True

    # ============================================================*

    # UNDO*

    # ============================================================*

    def undo(self):

        if not self.move_history:

            return False

        _action, player, board_copy, last_move_before = (

            self.move_history.pop()

        )

        self.board[:] = board_copy

        self.current_player = player

        self.game_over = False

        self.winner = None

        self.last_move = last_move_before

        return True

    # ============================================================*

    # IMMEDIATE WINNING MOVES*

    # ============================================================*

    def winning_moves(

        self,

        player,

        candidates=None,

    ):

        if candidates is None:

            candidates = self.candidate_actions(

                radius=4

            )

        result = []

        for action in candidates:

            if self.would_win(

                action,

                player,

            ):

                result.append(action)

        return result

    # ============================================================*

    # PATTERN EVALUATION*

    # ============================================================*

    def line_pattern(

        self,

        row,

        col,

        dr,

        dc,

        player,

    ):

        if self.board[row, col] != player:

            return 0, 0

        # --------------------------------------------------------*

        # Forward*

        # --------------------------------------------------------*

        forward = 0

        r = row + dr

        c = col + dc

        while (

            0 <= r < GRID_SIZE

            and

            0 <= c < GRID_SIZE

            and

            self.board[r, c] == player

        ):

            forward += 1

            r += dr

            c += dc

        open_forward = (

            0 <= r < GRID_SIZE

            and

            0 <= c < GRID_SIZE

            and

            self.board[r, c] == 0

        )

        # --------------------------------------------------------*

        # Backward*

        # --------------------------------------------------------*

        backward = 0

        r = row - dr

        c = col - dc

        while (

            0 <= r < GRID_SIZE

            and

            0 <= c < GRID_SIZE

            and

            self.board[r, c] == player

        ):

            backward += 1

            r -= dr

            c -= dc

        open_backward = (

            0 <= r < GRID_SIZE

            and

            0 <= c < GRID_SIZE

            and

            self.board[r, c] == 0

        )

        count = (

            1

            + forward

            + backward

        )

        open_ends = (

            int(open_forward)

            + int(open_backward)

        )

        return (

            count,

            open_ends,

        )

    def position_score(

        self,

        action,

        player,

    ):

        row = action // GRID_SIZE

        col = action % GRID_SIZE

        if self.board[row, col] != 0:

            return -999999

        self.board[row, col] = player

        score = 0.0

        directions = [

            (0, 1),

            (1, 0),

            (1, 1),

            (1, -1),

        ]

        patterns = []

        for dr, dc in directions:

            count, open_ends = (

                self.line_pattern(

                    row,

                    col,

                    dr,

                    dc,

                    player,

                )

            )

            patterns.append(

                (

                    count,

                    open_ends,

                )

            )

        # Restore*

        self.board[row, col] = 0

        for count, open_ends in patterns:

            # Five*

            if count >= 5:

                score += 1_000_000

            # Open four*

            elif count == 4:

                if open_ends == 2:

                    score += 100_000

                elif open_ends == 1:

                    score += 20_000

            # Open three*

            elif count == 3:

                if open_ends == 2:

                    score += 8_000

                elif open_ends == 1:

                    score += 1_000

            # Two*

            elif count == 2:

                if open_ends == 2:

                    score += 150

                elif open_ends == 1:

                    score += 30

        # --------------------------------------------------------*

        # Center preference*

        # --------------------------------------------------------*

        center = GRID_SIZE // 2

        distance = (

            abs(row - center)

            + abs(col - center)

        )

        score += max(

            0,

            30 - distance,

        )

        return score

    # ============================================================*

    # DOUBLE THREAT*

    #*

    # Simulate player placing `candidate`.*

    #*

    # Return:*

    #   999 = wins immediately*

    #   2   = creates at least two winning replies*

    #   1   = creates one winning reply*

    #   0   = no immediate winning reply*

    # ============================================================*

    def count_winning_replies(

        self,

        player,

        candidate,

    ):

        row = candidate // GRID_SIZE

        col = candidate % GRID_SIZE

        if self.board[row, col] != 0:

            return 0

        self.board[row, col] = player

        # Immediate win*

        if self.check_winner(

            row,

            col,

            player,

        ):

            self.board[row, col] = 0

            return 999

        replies = self.candidate_actions(

            radius=4

        )

        wins = 0

        for action in replies:

            if self.would_win(

                action,

                player,

            ):

                wins += 1

                # We only care about:*

                # 0 / 1 / 2+*

                if wins >= 2:

                    break

        self.board[row, col] = 0

        return wins

    # ============================================================*

    # STATE FOR DQN*

    # ============================================================*

    def get_state(

        self,

        current_player,

    ):

        opponent = -current_player

        state = np.zeros(

            (

                GRID_SIZE,

                GRID_SIZE,

                3,

            ),

            dtype=np.float32,

        )

        # Channel 0 = empty*

        state[..., 0] = (

            self.board == 0

        ).astype(np.float32)

        # Channel 1 = current player*

        state[..., 1] = (

            self.board == current_player

        ).astype(np.float32)

        # Channel 2 = opponent*

        state[..., 2] = (

            self.board == opponent

        ).astype(np.float32)

        return state





# ================================================================*

# AI*

# ================================================================*

class DQNBot:

    def __init__(

        self,

        level,

    ):

        if level not in LEVEL_CONFIG:

            raise ValueError(

                f"Unknown level: {level}"

            )

        self.level = level

        self.cfg = LEVEL_CONFIG[level]

        self.model = GomokuDQN().to(

            DEVICE

        )

        self.model.eval()

        self.model_path = os.path.join(

            MODEL_DIR,

            f"bot_{level}.pth",

        )

        self.loaded = False

        # Search state: Hard mode is time-bounded rather than allowed to
        # recurse indefinitely in tactical positions.
        self._search_deadline = 0.0
        self._search_nodes = 0
        self._search_timed_out = False

        self.load_model()

    # ============================================================*

    # LOAD*

    # ============================================================*

    def load_model(self):

        if not os.path.exists(

            self.model_path

        ):

            print(

                "[WARN] Model not found:"

            )

            print(

                f"       {self.model_path}"

            )

            print(

                "[WARN] Bot will use tactical fallback."

            )

            return

        print(

            f"[LOAD] {self.model_path}"

        )

        try:

            checkpoint = torch.load(

                self.model_path,

                map_location=DEVICE,

                weights_only=False,

            )

            if isinstance(

                checkpoint,

                dict,

            ):

                state_dict = checkpoint.get(

                    "policy_net"

                )

                if state_dict is None:

                    state_dict = checkpoint

            else:

                state_dict = checkpoint

            self.model.load_state_dict(

                state_dict,

                strict=True,

            )

            self.model.eval()

            self.loaded = True

            print(

                "[OK] Model loaded."

            )

        except RuntimeError as exc:

            print()

            print(

                "[ERROR] Model architecture mismatch."

            )

            print(

                "The game model definition does not match the trainer."

            )

            print(

                f"File: {self.model_path}"

            )

            print(

                f"Details: {exc}"

            )

            print()

            self.loaded = False

    # ============================================================*

    # DQN*

    # ============================================================*

    @torch.no_grad()

    def q_values(

        self,

        game,

        player,

    ):

        state = game.get_state(

            player

        )

        tensor = (

            torch.from_numpy(

                state

            )

            .permute(

                2,

                0,

                1,

            )

            .unsqueeze(0)

            .to(

                DEVICE,

                dtype=torch.float32,

            )

        )

        if DEVICE.type == "cuda":

            with torch.autocast(

                device_type="cuda",

                dtype=torch.float16,

            ):

                q = self.model(

                    tensor

                )[0]

        else:

            q = self.model(

                tensor

            )[0]

        return q.float()

    # ============================================================*

    # TACTICAL MOVE*

    #*

    # Priority:*

    #*

    # 1. WIN NOW*

    # 2. BLOCK WIN NOW*

    # 3. STOP OPPONENT DOUBLE THREAT*

    # 4. STOP OPPONENT 3 -> 4 / OPEN FOUR SETUP*

    # 5. CREATE OUR DOUBLE THREAT*

    #*

    # This layer intentionally runs BEFORE DQN.*

    #*

    # Later we can insert Negamax AFTER this layer.*

    # ============================================================*

    def tactical_move(

        self,

        game,

        player,

        candidates,

    ):

        opponent = -player

        # --------------------------------------------------------*

        # 1. WIN NOW*

        # --------------------------------------------------------*

        winning = game.winning_moves(

            player,

            candidates,

        )

        if winning:

            print(

                f"[TACTIC] WIN {winning[0] // GRID_SIZE},"

                f"{winning[0] % GRID_SIZE}"

            )

            return winning[0]

        # --------------------------------------------------------*

        # 2. BLOCK OPPONENT WIN NOW*

        #*

        # Important:*

        #*

        # If opponent has multiple immediate wins, blocking*

        # only one is NOT enough.*

        #*

        # We therefore continue into deeper threat detection.*

        # --------------------------------------------------------*

        opponent_wins = game.winning_moves(

            opponent,

            candidates,

        )

        if len(opponent_wins) == 1:

            action = opponent_wins[0]

            print(

                f"[TACTIC] BLOCK WIN "

                f"{action // GRID_SIZE},"

                f"{action % GRID_SIZE}"

            )

            return action

        # If opponent has 2+ immediate winning moves,*

        # the current position is already tactically losing*

        # unless we can create a forcing counter-threat.*

        #*

        # We do NOT blindly assume that blocking the first one*

        # solves the position.*

        #*

        # Continue below and look for forcing moves.*

        # --------------------------------------------------------*

        # 3. STOP OPPONENT DOUBLE THREAT*

        #*

        # Example:*

        #*

        # Opponent plays:*

        #*

        #   .XXX.*

        #*

        # or creates:*

        #*

        #   XX.XX*

        #*

        # If that move creates 2+ winning replies, we must*

        # occupy that square BEFORE opponent gets it.*

        # --------------------------------------------------------*

        if self.cfg["threat_search"]:

            # Limit the scan to the top 30 candidates by opponent pattern
            # strength. A double threat always sits on a high-scoring square,
            # so the important candidates are found here (same pattern as
            # step 5's threat_candidates[:20]).
            scan_candidates = sorted(

                candidates,

                key=lambda a:

                    game.position_score(

                        a,

                        opponent,

                    ),

                reverse=True,

            )

            scan_candidates = (

                scan_candidates[:30]

            )

            dangerous_moves = []

            for action in scan_candidates:

                if game.board[

                    action // GRID_SIZE,

                    action % GRID_SIZE,

                ] != 0:

                    continue

                count = (

                    game.count_winning_replies(

                        opponent,

                        action,

                    )

                )

                if count >= 2:

                    score = game.position_score(

                        action,

                        opponent,

                    )

                    dangerous_moves.append(

                        (

                            count,

                            score,

                            action,

                        )

                    )

            if dangerous_moves:

                dangerous_moves.sort(

                    key=lambda x: (

                        x[0],

                        x[1],

                    ),

                    reverse=True,

                )

                action = dangerous_moves[0][2]

                print(

                    f"[TACTIC] STOP DOUBLE THREAT "

                    f"{action // GRID_SIZE},"

                    f"{action % GRID_SIZE} "

                    f"threats={dangerous_moves[0][0]}"

                )

                return action

        # --------------------------------------------------------*

        # 4. STOP OPPONENT 3 -> 4*

        #*

        # This is the important change for Medium.*

        #*

        # We simulate:*

        #*

        #   "What happens if the opponent plays here?"*

        #*

        # If that creates ONE immediate winning reply, the*

        # opponent has effectively created a 4/open-four style*

        # threat and we should normally occupy that square now.*

        #*

        # This catches:*

        #*

        #   XXX.*

        #   .XXX*

        #   XX.X*

        #   X.XX*

        #*

        # and similar tactical structures.*

        #*

        # Therefore the bot does NOT simply wait for a visible*

        # four on the board.*

        # --------------------------------------------------------*

        if self.cfg["threat_search"]:

            # Limit the scan to the top 30 candidates by opponent pattern
            # strength (same pattern as step 5's threat_candidates[:20]).
            scan_candidates = sorted(

                candidates,

                key=lambda a:

                    game.position_score(

                        a,

                        opponent,

                    ),

                reverse=True,

            )

            scan_candidates = (

                scan_candidates[:30]

            )

            threat_blocks = []

            for action in scan_candidates:

                row = action // GRID_SIZE

                col = action % GRID_SIZE

                if game.board[row, col] != 0:

                    continue

                # Simulate opponent move.*

                game.board[row, col] = opponent

                # If opponent wins immediately, this should*

                # already have been handled above.*

                if game.check_winner(

                    row,

                    col,

                    opponent,

                ):

                    game.board[row, col] = 0

                    continue

                # Find opponent's immediate winning replies.*

                reply_candidates = (

                    game.candidate_actions(

                        radius=4

                    )

                )

                winning_replies = (

                    game.winning_moves(

                        opponent,

                        reply_candidates,

                    )

                )

                threat_count = len(

                    winning_replies

                )

                # Pattern strength of the setup.*

                threat_score = game.position_score(

                    action,

                    opponent,

                )

                game.board[row, col] = 0

                # One or more immediate winning replies*

                # means this is a dangerous setup.*

                if threat_count >= 2 or threat_score >= 20_000:

                    threat_blocks.append(

                        (

                            threat_count,

                            threat_score,

                            action,

                        )

                    )

            if threat_blocks:

                # First prioritize number of winning replies,*

                # then pattern strength.*

                threat_blocks.sort(

                    key=lambda x: (

                        x[0],

                        x[1],

                    ),

                    reverse=True,

                )

                action = threat_blocks[0][2]

                print(

                    f"[TACTIC] PREVENT THREAT "

                    f"{action // GRID_SIZE},"

                    f"{action % GRID_SIZE} "

                    f"replies={threat_blocks[0][0]} "

                    f"score={threat_blocks[0][1]:.0f}"

                )

                return action

        # --------------------------------------------------------*

        # 5. CREATE OUR DOUBLE THREAT*

        # --------------------------------------------------------*

        if self.cfg["threat_search"]:

            threat_candidates = sorted(

                candidates,

                key=lambda a:

                    game.position_score(

                        a,

                        player,

                    ),

                reverse=True,

            )

            # Limit tactical scan.*

            threat_candidates = (

                threat_candidates[:20]

            )

            best_threat = None

            best_count = 0

            best_score = -float("inf")

            for action in threat_candidates:

                count = (

                    game.count_winning_replies(

                        player,

                        action,

                    )

                )

                if count > best_count:

                    best_count = count

                    best_threat = action

                    best_score = game.position_score(

                        action,

                        player,

                    )

                elif (

                    count == best_count

                    and count >= 1

                ):

                    score = game.position_score(

                        action,

                        player,

                    )

                    if score > best_score:

                        best_threat = action

                        best_score = score

            # Double threat = 2+ winning replies.*

            if (

                best_threat is not None

                and best_count >= 2

            ):

                print(

                    f"[TACTIC] CREATE DOUBLE THREAT "

                    f"{best_threat // GRID_SIZE},"

                    f"{best_threat % GRID_SIZE} "

                    f"threats={best_count}"

                )

                return best_threat

        return None

    # ============================================================*

    # TOP K DQN*

    # ============================================================*

    def dqn_top_moves(

        self,

        game,

        player,

        candidates,

    ):

        if not candidates:

            return []

        # No model -> tactical / positional fallback.*

        if not self.loaded:

            return sorted(

                candidates,

                key=lambda a:

                    game.position_score(

                        a,

                        player,

                    ),

                reverse=True,

            )[

                :self.cfg["top_k"]

            ]

        q = self.q_values(

            game,

            player,

        )

        actions = torch.tensor(

            candidates,

            dtype=torch.long,

            device=DEVICE,

        )

        values = q[

            actions

        ]

        count = min(

            self.cfg["top_k"],

            len(candidates),

        )

        _, top_indices = torch.topk(

            values,

            k=count,

        )

        result = [

            int(

                actions[index].item()

            )

            for index in top_indices

        ]

        return result

    # ============================================================*

    # NEGAMAX / ALPHA-BETA SEARCH*

    #*

    # DQN is used for root move ordering.  The search itself uses*

    # tactical forcing moves + a board evaluator, so it can see*

    # multi-move sequences that the DQN alone often misses.*

    # ============================================================*

    def _line_score(self, line, player):

        """Score one line for player.  '#' means opponent/blocker."""

        me = "X"

        empty = "."

        opp = "O"

        chars = []

        for value in line:

            if value == player:

                chars.append(me)

            elif value == 0:

                chars.append(empty)

            else:

                chars.append(opp)

        text = "".join(chars)

        padded = opp + text + opp

        score = 0

        # Winning / four patterns.*

        score += padded.count(".XXXX.") * 120000

        score += padded.count("OXXXX.") * 25000

        score += padded.count(".XXXXO") * 25000

        # Broken fours.  These are especially important in Gomoku.*

        for pattern in (".XXX.X.", ".XX.XX.", ".X.XXX."):

            score += padded.count(pattern) * 70000

        for pattern in ("OXXX.X.", ".XXX.XO", "OXX.XX.", ".XX.XXO", "OX.XXX.", ".X.XXXO"):

            score += padded.count(pattern) * 14000

        # Open / closed threes.*

        score += padded.count(".XXX.") * 9000

        for pattern in (".XX.X.", ".X.XX."):

            score += padded.count(pattern) * 4500

        score += padded.count("OXXX.") * 1200

        score += padded.count(".XXXO") * 1200

        # Twos.*

        score += padded.count(".XX.") * 180

        score += padded.count("OXX.") * 35

        score += padded.count(".XXO") * 35

        # Raw stone count is a small tie breaker.*

        score += text.count("X") * 2

        return score

    def evaluate_position(self, game, player, check_terminal=False):
        """Static evaluation from player's point of view.

        Search already checks terminal states from the last move, so the
        expensive full-board terminal scan is disabled by default here.
        ``check_terminal=True`` remains available for external callers.
        """
        opponent = -player
        board = game.board

        if check_terminal:
            own_stones = np.argwhere(board == player)
            for r, c in own_stones:
                if game.check_winner(int(r), int(c), player):
                    return 10_000_000

            opp_stones = np.argwhere(board == opponent)
            for r, c in opp_stones:
                if game.check_winner(int(r), int(c), opponent):
                    return -10_000_000

        total = 0

        for line in _LINE_INDICES:
            vals = [board[r, c] for (r, c) in line]
            total += self._line_score(vals, player)
            total -= self._line_score(vals, opponent) * 1.15

        center = GRID_SIZE // 2
        own_center = 0
        opp_center = 0
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                distance = abs(r - center) + abs(c - center)
                bonus = max(0, 12 - distance)
                if board[r, c] == player:
                    own_center += bonus
                elif board[r, c] == opponent:
                    opp_center += bonus

        total += own_center - opp_center
        return int(total)

    # ============================================================
    # CRITICAL PATTERN DETECTION
    # ============================================================

    class _SearchTimeout(Exception):
        pass

    def _start_search(self):
        self._search_deadline = (
            time.perf_counter()
            + float(self.cfg.get("search_time_limit", 1.5))
        )
        self._search_nodes = 0
        self._search_timed_out = False

    def _tick_search(self):
        self._search_nodes += 1
        if (
            self._search_nodes & 63 == 0
            and time.perf_counter() >= self._search_deadline
        ):
            self._search_timed_out = True
            raise self._SearchTimeout()
        if self._search_nodes >= int(self.cfg.get("search_node_limit", 18000)):
            self._search_timed_out = True
            raise self._SearchTimeout()

    def _is_terminal(self, game, player, last_move=None, last_player=None):
        """Fast terminal check using only the move that was just played."""
        if last_move is None or last_player is None:
            return None

        row = last_move // GRID_SIZE
        col = last_move % GRID_SIZE
        if game.check_winner(row, col, last_player):
            return False if last_player != player else True
        return None

    def _move_order_score(self, game, action, player):
        """Cheap ordering score; avoids expensive position_score on every move."""
        row = action // GRID_SIZE
        col = action % GRID_SIZE
        center = GRID_SIZE // 2
        score = 20 - 2 * (abs(row - center) + abs(col - center))
        board = game.board
        opponent = -player

        r0 = max(0, row - 1)
        r1 = min(GRID_SIZE, row + 2)
        c0 = max(0, col - 1)
        c1 = min(GRID_SIZE, col + 2)
        local = board[r0:r1, c0:c1]
        score += int(np.count_nonzero(local == player)) * 8
        score += int(np.count_nonzero(local == opponent)) * 6
        return score

    def _ordered_threat_moves(self, game, player, scan_limit=None):
        """Compact threat move generator used by root and quiescence search."""
        self._tick_search()
        opponent = -player
        candidates = game.candidate_actions(
            radius=max(3, int(self.cfg.get("radius", 3)))
        )
        if not candidates:
            return []

        # Forced wins/blocks are always returned immediately.
        wins = game.winning_moves(player, candidates)
        if wins:
            return wins

        opponent_wins = game.winning_moves(opponent, candidates)
        if opponent_wins:
            return opponent_wins

        ranked = sorted(
            candidates,
            key=lambda a: self._move_order_score(game, a, player),
            reverse=True,
        )
        limit = int(
            scan_limit
            if scan_limit is not None
            else self.cfg.get("search_tactical_scan", 10)
        )
        scan = ranked[:max(1, limit)]

        forcing = []
        opponent_setups = []

        for action in scan:
            self._tick_search()
            row = action // GRID_SIZE
            col = action % GRID_SIZE
            if game.board[row, col] != 0:
                continue

            # Our forcing move.
            game.board[row, col] = player
            try:
                if game.check_winner(row, col, player):
                    return [action]
                own_count = game.winning_moves(
                    player,
                    game.candidate_actions(radius=3),
                )
            finally:
                game.board[row, col] = 0

            if own_count:
                forcing.append(
                    (len(own_count), self._move_order_score(game, action, player), action)
                )

            # Opponent setup: occupy the square if it gives them a direct
            # win or creates a strong immediate threat.
            game.board[row, col] = opponent
            try:
                if game.check_winner(row, col, opponent):
                    opponent_setups.append((999, 10_000_000, action))
                    continue
                opp_count = game.winning_moves(
                    opponent,
                    game.candidate_actions(radius=3),
                )
                if opp_count:
                    opponent_setups.append(
                        (len(opp_count), self._move_order_score(game, action, opponent), action)
                    )
            finally:
                game.board[row, col] = 0

        opponent_setups.sort(reverse=True)
        forcing.sort(reverse=True)

        result = []
        seen = set()
        for _, _, action in opponent_setups + forcing:
            if action not in seen:
                seen.add(action)
                result.append(action)

        return result[:max(4, limit)]

    def _quiescence(self, game, player, alpha, beta, qdepth,
                    last_move=None, last_player=None):
        """Short tactical extension. Never grows beyond configured qdepth."""
        self._tick_search()

        terminal_result = self._is_terminal(
            game, player, last_move, last_player
        )
        if terminal_result is True:
            return 10_000_000 + qdepth, None
        if terminal_result is False:
            return -10_000_000 - qdepth, None

        stand_pat = self.evaluate_position(game, player)
        if qdepth <= 0 or not np.any(game.board == 0):
            return stand_pat, None

        opponent = -player
        opponent_wins = game.winning_moves(
            opponent,
            game.candidate_actions(radius=3),
        )
        if opponent_wins:
            tactical = opponent_wins
        else:
            tactical = self._ordered_threat_moves(
                game,
                player,
                scan_limit=int(self.cfg.get("quiescence_scan", 6)),
            )

        if not tactical:
            return stand_pat, None

        best_value = stand_pat
        best_move = None
        if stand_pat > alpha:
            alpha = stand_pat
        if alpha >= beta:
            return stand_pat, None

        for move in tactical[:int(self.cfg.get("quiescence_scan", 6))]:
            self._tick_search()
            row = move // GRID_SIZE
            col = move % GRID_SIZE
            if game.board[row, col] != 0:
                continue

            game.board[row, col] = player
            try:
                if game.check_winner(row, col, player):
                    value = 10_000_000 + qdepth
                else:
                    value, _ = self._quiescence(
                        game,
                        opponent,
                        -beta,
                        -alpha,
                        qdepth - 1,
                        last_move=move,
                        last_player=player,
                    )
                    value = -value
            finally:
                game.board[row, col] = 0

            if value > best_value:
                best_value = value
                best_move = move
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break

        return best_value, best_move

    def _search_candidates(self, game, player, preferred=None,
                           limit=8, tactical_scan=10):
        """Generate a small, ordered candidate set for alpha-beta."""
        self._tick_search()
        preferred = preferred or []
        preferred_rank = {move: i for i, move in enumerate(preferred)}
        candidates = game.candidate_actions(radius=self.cfg["radius"])
        if not candidates:
            return []

        opponent = -player
        wins = game.winning_moves(player, candidates)
        opponent_wins = game.winning_moves(opponent, candidates)
        forced = list(dict.fromkeys(wins + opponent_wins))

        # DQN-preferred moves first, then cheap local ordering.
        positional = sorted(
            candidates,
            key=lambda a: (
                0 if a in preferred_rank else 1,
                preferred_rank.get(a, 10_000),
                -self._move_order_score(game, a, player),
            ),
        )

        scan = positional[:max(limit, tactical_scan)]
        forcing = []
        for action in scan:
            self._tick_search()
            if action in forced:
                continue
            count = game.count_winning_replies(player, action)
            if count >= 1:
                forcing.append(action)
            elif game.position_score(action, player) >= 16_000:
                forcing.append(action)

        ordered = []
        seen = set()
        for action in forced + forcing + positional:
            if action not in seen:
                seen.add(action)
                ordered.append(action)

        return ordered[:limit]

    def _negamax(self, game, player, depth, alpha, beta,
                 preferred=None, last_move=None, last_player=None):
        """Negamax alpha-beta with bounded tactical quiescence."""
        self._tick_search()

        terminal_result = self._is_terminal(
            game, player, last_move, last_player
        )
        if terminal_result is True:
            return 10_000_000 + depth, None
        if terminal_result is False:
            return -10_000_000 - depth, None

        if depth <= 0:
            return self._quiescence(
                game,
                player,
                alpha,
                beta,
                int(self.cfg.get("quiescence_depth", 2)),
                last_move=last_move,
                last_player=last_player,
            )

        if not np.any(game.board == 0):
            return self.evaluate_position(game, player), None

        moves = self._search_candidates(
            game,
            player,
            preferred=preferred,
            limit=int(self.cfg["search_branch"]),
            tactical_scan=int(self.cfg["search_tactical_scan"]),
        )
        if not moves:
            return self.evaluate_position(game, player), None

        opponent = -player
        best_value = -float("inf")
        best_move = moves[0]

        for move in moves:
            self._tick_search()
            row = move // GRID_SIZE
            col = move % GRID_SIZE
            if game.board[row, col] != 0:
                continue

            game.board[row, col] = player
            try:
                if game.check_winner(row, col, player):
                    value = 10_000_000 + depth
                else:
                    value, _ = self._negamax(
                        game,
                        opponent,
                        depth - 1,
                        -beta,
                        -alpha,
                        preferred=None,
                        last_move=move,
                        last_player=player,
                    )
                    value = -value
            finally:
                game.board[row, col] = 0

            if value > best_value:
                best_value = value
                best_move = move
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break

        return best_value, best_move

    def search_move(self, game, player, candidate_moves):
        """Time-bounded iterative-deepening root search.

        The last fully completed iteration is always returned, so Hard mode
        stays responsive even when a tactical position becomes expensive.
        """
        if not candidate_moves:
            return None

        self._start_search()
        target_depth = int(self.cfg.get("search_depth", 4))
        branch = int(self.cfg.get("search_branch", 8))
        best_move = candidate_moves[0]
        completed_depth = 0

        root_moves = []
        seen = set()
        for move in candidate_moves:
            row = move // GRID_SIZE
            col = move % GRID_SIZE
            if (
                0 <= row < GRID_SIZE
                and 0 <= col < GRID_SIZE
                and game.board[row, col] == 0
                and move not in seen
            ):
                seen.add(move)
                root_moves.append(move)

        if not root_moves:
            return None

        try:
            local = game.candidate_actions(
                radius=max(3, int(self.cfg["radius"]))
            )
            tactical = []
            tactical.extend(game.winning_moves(player, local))
            tactical.extend(game.winning_moves(-player, local))
            tactical.extend(
                self._ordered_threat_moves(
                    game,
                    player,
                    scan_limit=int(self.cfg.get("root_tactical_scan", 10)),
                )
            )

            tactical_unique = []
            tactical_seen = set()
            for move in tactical:
                if move not in tactical_seen and game.board[move // GRID_SIZE, move % GRID_SIZE] == 0:
                    tactical_seen.add(move)
                    tactical_unique.append(move)

            for move in tactical_unique:
                if move not in seen:
                    root_moves.append(move)
                    seen.add(move)

            protected = set(tactical_unique)
            normal_root = [m for m in root_moves if m not in protected]
            root_moves = normal_root[:branch] + [m for m in tactical_unique if m not in normal_root[:branch]]

            # Immediate wins are deterministic and need no search.
            wins = game.winning_moves(player, local)
            if wins:
                return wins[0]

            print(
                f"[SEARCH] target={target_depth} "
                f"qdepth={self.cfg.get('quiescence_depth', 2)} "
                f"root={len(root_moves)} branch={branch} "
                f"time={self.cfg.get('search_time_limit', 1.5):.2f}s"
            )

            best_move = root_moves[0]
            best_score = -float("inf")
            completed_depth = 0

            # Iterative deepening: 1 -> 2 -> ... -> target.
            for depth in range(1, target_depth + 1):
                self._tick_search()
                iteration_best = best_move
                iteration_score = -float("inf")
                alpha = -float("inf")
                beta = float("inf")
                move_order = root_moves[:]

                # Previous best gets searched first, improving alpha-beta pruning.
                if best_move in move_order:
                    move_order.remove(best_move)
                    move_order.insert(0, best_move)

                for move in move_order:
                    self._tick_search()
                    row = move // GRID_SIZE
                    col = move % GRID_SIZE
                    if game.board[row, col] != 0:
                        continue

                    game.board[row, col] = player
                    try:
                        if game.check_winner(row, col, player):
                            score = 10_000_000 + depth
                        else:
                            score, _ = self._negamax(
                                game,
                                -player,
                                depth - 1,
                                -beta,
                                -alpha,
                                preferred=None,
                                last_move=move,
                                last_player=player,
                            )
                            score = -score
                    finally:
                        game.board[row, col] = 0

                    if score > iteration_score:
                        iteration_score = score
                        iteration_best = move
                    if score > alpha:
                        alpha = score

                # Only commit a result after the whole depth finished.
                best_move = iteration_best
                best_score = iteration_score
                completed_depth = depth

            print(
                f"[SEARCH] best={best_move // GRID_SIZE},{best_move % GRID_SIZE} "
                f"score={best_score:.0f} depth={completed_depth} "
                f"nodes={self._search_nodes}"
            )
            return best_move

        except DQNBot._SearchTimeout:
            print(
                f"[SEARCH] timeout depth={completed_depth if 'completed_depth' in locals() else 0} "
                f"nodes={self._search_nodes} "
                f"best={best_move // GRID_SIZE},{best_move % GRID_SIZE}"
            )
            return best_move
        finally:
            self._search_deadline = 0.0

    # GET MOVE*

    # ============================================================*

    def get_move(

        self,

        game,

        player,

    ):

        candidates = game.candidate_actions(

            radius=self.cfg["radius"]

        )

        if not candidates:

            return None

        # --------------------------------------------------------*

        # First move*

        # --------------------------------------------------------*

        if not np.any(

            game.board != 0

        ):

            center = GRID_SIZE // 2

            return (

                center * GRID_SIZE

                + center

            )

        # --------------------------------------------------------*

        # Tactical layer*

        #*

        # IMPORTANT:*

        # Tactical always comes BEFORE DQN.*

        # --------------------------------------------------------*

        tactical = self.tactical_move(

            game,

            player,

            candidates,

        )

        if tactical is not None:

            return tactical

        # --------------------------------------------------------*

        # Easy randomness*

        #*

        # Tactical protection above still applies.*

        # --------------------------------------------------------*

        if (

            self.level == "easy"

            and random.random()

            < self.cfg[

                "random_probability"

            ]

        ):

            return random.choice(

                candidates

            )

        # --------------------------------------------------------*

        # DQN ranking*

        # --------------------------------------------------------*

        top_moves = self.dqn_top_moves(

            game,

            player,

            candidates,

        )

        if not top_moves:

            return random.choice(

                candidates

            )

        # --------------------------------------------------------*

        # Medium / Hard temporary search*

        #*

        # Later this is where Negamax can be inserted.*

        # --------------------------------------------------------*

        if self.cfg["search"]:

            searched = self.search_move(

                game,

                player,

                top_moves,

            )

            if searched is not None:

                return searched

        # --------------------------------------------------------*

        # Fallback for Hard/Medium when search fails or DQN empty

        # --------------------------------------------------------*

        if len(top_moves) > 0:
            return top_moves[0]

        # Last resort: pick random candidate
        return random.choice(candidates)





# ================================================================*

# AI VS AI*

# ================================================================*

def play_ai_vs_ai(game, bot_a, bot_b, max_moves=300, stop_flag=None):

    """Play a full game between two bots.

    Args:
        game: the ``GomokuGame`` to play on.
        bot_a: bot that plays as player 1 (human side).
        bot_b: bot that plays as player -1 (bot side).
        max_moves: safety cap on the number of moves.
        stop_flag: optional callable; if it returns truthy the game stops
            early and returns 0 (no winner).

    Returns:
        The winner (``1``, ``-1``) if the game ended in a win, ``0`` if it
        ended in a draw, was stopped early, or hit ``max_moves``.
    """

    moves = 0

    while not game.game_over and moves < max_moves:

        if stop_flag is not None and stop_flag():

            break

        player = game.current_player

        bot = bot_a if player == 1 else bot_b

        action = bot.get_move(game, player)

        if action is None:

            break

        game.make_move(action, player)

        game.current_player = -player

        moves += 1

    if game.game_over:

        return game.winner

    return 0


# ================================================================*

# UI*

# ================================================================*

class GomokuUI:

    def __init__(

        self,

        level,

    ):

        pygame.init()

        self.screen = pygame.display.set_mode(

            (

                WINDOW_SIZE,

                WINDOW_SIZE + 55,

            )

        )

        pygame.display.set_caption(

            "Gomoku AI"

        )

        self.clock = pygame.time.Clock()

        self.font = pygame.font.SysFont(

            "Arial",

            22,

            bold=True,

        )

        self.small_font = pygame.font.SysFont(

            "Arial",

            17,

        )

        self.level = level

        self.game = GomokuGame()

        self.bot = DQNBot(

            level

        )

        self.running = True

        self.ai_move_pending = False

        self.ai_move_time = 0.0

        self.ai_thread = None

        self.message = (

            "Your turn"

        )

        self.stats = {

            "win": 0,

            "loss": 0,

            "draw": 0,

        }

        self.ai_vs_ai_stop = False

        self.ai_vs_ai_running = False

        self.ai_vs_ai_thread = None

    # ============================================================*

    # STATS*

    # ============================================================*

    def _update_stats(self):

        if not self.game.game_over:

            return

        winner = self.game.winner

        if winner == self.game.human:

            self.stats["win"] += 1

        elif winner == self.game.bot:

            self.stats["loss"] += 1

        else:

            self.stats["draw"] += 1

    # ============================================================*

    # AI VS AI*

    # ============================================================*

    def _ai_vs_ai_work(self):

        try:

            bot_a = DQNBot(

                self.level

            )

            bot_b = DQNBot(

                self.level

            )

            play_ai_vs_ai(

                self.game,

                bot_a,

                bot_b,

                stop_flag=lambda: self.ai_vs_ai_stop,

            )

        finally:

            self.ai_vs_ai_running = False

    # ============================================================*

    # BOARD POSITION*

    # ============================================================*

    def cell_center(

        self,

        row,

        col,

    ):

        return (

            BOARD_OFFSET

            + col * CELL_SIZE

            + CELL_SIZE // 2,

            BOARD_OFFSET

            + row * CELL_SIZE

            + CELL_SIZE // 2,

        )

    # ============================================================*

    # DRAW*

    # ============================================================*

    def draw(self):

        self.screen.fill(

            BOARD_COLOR

        )

        # --------------------------------------------------------*

        # Grid*

        # --------------------------------------------------------*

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

                self.screen,

                GRID_COLOR,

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

                self.screen,

                GRID_COLOR,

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

        # --------------------------------------------------------*

        # Star points*

        # --------------------------------------------------------*

        hoshi = [

            (3, 3),

            (3, 11),

            (7, 7),

            (11, 3),

            (11, 11),

        ]

        for r, c in hoshi:

            cx, cy = self.cell_center(

                r,

                c,

            )

            pygame.draw.circle(

                self.screen,

                GRID_COLOR,

                (cx, cy),

                4,

            )

        # --------------------------------------------------------*

        # Pieces*

        # --------------------------------------------------------*

        for r in range(

            GRID_SIZE

        ):

            for c in range(

                GRID_SIZE

            ):

                value = self.game.board[

                    r,

                    c

                ]

                if value == 0:

                    continue

                cx, cy = self.cell_center(

                    r,

                    c,

                )

                # Human*

                if value == 1:

                    pygame.draw.line(

                        self.screen,

                        BLACK_COLOR,

                        (

                            cx - 11,

                            cy - 11,

                        ),

                        (

                            cx + 11,

                            cy + 11,

                        ),

                        4,

                    )

                    pygame.draw.line(

                        self.screen,

                        BLACK_COLOR,

                        (

                            cx + 11,

                            cy - 11,

                        ),

                        (

                            cx - 11,

                            cy + 11,

                        ),

                        4,

                    )

                # AI*

                else:

                    pygame.draw.circle(

                        self.screen,

                        WHITE_COLOR,

                        (

                            cx,

                            cy,

                        ),

                        12,

                        3,

                    )

        # --------------------------------------------------------*

        # Last move highlight*

        # --------------------------------------------------------*

        if self.game.last_move:

            r, c = self.game.last_move

            cx, cy = self.cell_center(

                r,

                c,

            )

            pygame.draw.circle(

                self.screen,

                HIGHLIGHT_COLOR,

                (

                    cx,

                    cy,

                ),

                4,

            )

        # --------------------------------------------------------*

        # Bottom bar*

        # --------------------------------------------------------*

        pygame.draw.rect(

            self.screen,

            (20, 110, 105),

            (

                0,

                WINDOW_SIZE,

                WINDOW_SIZE,

                55,

            ),

        )

        if self.game.game_over:

            if self.game.winner == 1:

                text = "YOU WIN"

            elif self.game.winner == -1:

                text = "AI WINS"

            else:

                text = "DRAW"

        elif self.game.current_player == 1:

            text = "Your turn"

        else:

            text = "AI thinking..."

        surf = self.font.render(

            text,

            True,

            TEXT_COLOR,

        )

        self.screen.blit(

            surf,

            (

                15,

                WINDOW_SIZE + 15,

            ),

        )

        level_text = (

            f"Level: "

            f"{self.level.upper()}"

        )

        level_surf = self.small_font.render(

            level_text,

            True,

            TEXT_COLOR,

        )

        self.screen.blit(

            level_surf,

            (

                WINDOW_SIZE

                - level_surf.get_width()

                - 15,

                WINDOW_SIZE + 18,

            ),

        )

        stats_text = (

            f"W {self.stats['win']} "

            f"| L {self.stats['loss']} "

            f"| D {self.stats['draw']}"

        )

        stats_surf = self.small_font.render(

            stats_text,

            True,

            TEXT_COLOR,

        )

        self.screen.blit(

            stats_surf,

            (

                WINDOW_SIZE

                - level_surf.get_width()

                - stats_surf.get_width()

                - 30,

                WINDOW_SIZE + 18,

            ),

        )

        pygame.display.flip()

    # ============================================================*

    # HUMAN MOVE*

    # ============================================================*

    def human_move(

        self,

        pos,

    ):

        if self.game.game_over:

            return

        if (

            self.game.current_player

            != self.game.human

        ):

            return

        x, y = pos

        if not (

            BOARD_OFFSET

            <= x

            < BOARD_OFFSET

            + GRID_SIZE * CELL_SIZE

        ):

            return

        if not (

            BOARD_OFFSET

            <= y

            < BOARD_OFFSET

            + GRID_SIZE * CELL_SIZE

        ):

            return

        col = int(

            (

                x

                - BOARD_OFFSET

            )

            / CELL_SIZE

        )

        row = int(

            (

                y

                - BOARD_OFFSET

            )

            / CELL_SIZE

        )

        action = (

            row * GRID_SIZE

            + col

        )

        if self.game.board[

            row,

            col

        ] != 0:

            return

        self.game.make_move(

            action,

            self.game.human,

        )

        self._update_stats()

        if not self.game.game_over:

            self.game.current_player = (

                self.game.bot

            )

    # ============================================================*

    # AI MOVE*

    # ============================================================*

    def ai_move(self):

        if self.game.game_over:

            return

        if (

            self.game.current_player

            != self.game.bot

        ):

            return

        if self.ai_thread is not None:

            return

        thread = threading.Thread(

            target=self._ai_move_work,

            daemon=True,

        )

        self.ai_thread = thread

        thread.start()

    def _ai_move_work(self):

        try:

            start = time.perf_counter()

            self.game.ai_thinking = True

            self.draw()

            action = self.bot.get_move(

                self.game,

                self.game.bot,

            )

            elapsed = (

                time.perf_counter()

                - start

            )

            self.game.ai_thinking = False

            if action is None:

                return

            self.game.make_move(

                action,

                self.game.bot,

            )

            self._update_stats()

            if not self.game.game_over:

                self.game.current_player = (

                    self.game.human

                )

            print(

                f"[AI] "

                f"{self.level.upper()} "

                f"move="

                f"{action // GRID_SIZE},"

                f"{action % GRID_SIZE} "

                f"time={elapsed:.3f}s"

            )

        finally:

            self.ai_thread = None

    # ============================================================*

    # LOOP*

    # ============================================================*

    def run(self):

        while self.running:

            for event in pygame.event.get():

                if event.type == pygame.QUIT:

                    self.running = False

                elif event.type == pygame.KEYDOWN:

                    # ------------------------------------------------*

                    # ESC*

                    # ------------------------------------------------*

                    if event.key == pygame.K_ESCAPE:

                        self.running = False

                    # ------------------------------------------------*

                    # Restart*

                    # ------------------------------------------------*

                    elif event.key == pygame.K_r:

                        self.game.reset()

                    # ------------------------------------------------*

                    # Easy*

                    # ------------------------------------------------*

                    elif event.key == pygame.K_1:

                        self.level = "easy"

                        self.bot = DQNBot(

                            "easy"

                        )

                        self.game.reset()

                    # ------------------------------------------------*

                    # Medium*

                    # ------------------------------------------------*

                    elif event.key == pygame.K_2:

                        self.level = "medium"

                        self.bot = DQNBot(

                            "medium"

                        )

                        self.game.reset()

                    # ------------------------------------------------*

                    # Hard*

                    # ------------------------------------------------*

                    elif event.key == pygame.K_3:

                        self.level = "hard"

                        self.bot = DQNBot(

                            "hard"

                        )

                        self.game.reset()

                    # ------------------------------------------------*

                    # Undo*

                    # ------------------------------------------------*

                    elif event.key == pygame.K_u:

                        self.game.undo()

                    # ------------------------------------------------*

                    # AI vs AI (start)*

                    # ------------------------------------------------*

                    elif event.key == pygame.K_s:

                        if not self.ai_vs_ai_running:

                            self.game.reset()

                            self.ai_vs_ai_stop = False

                            self.ai_vs_ai_running = True

                            self.ai_vs_ai_thread = threading.Thread(

                                target=self._ai_vs_ai_work

                            )

                            self.ai_vs_ai_thread.start()

                    # ------------------------------------------------*

                    # AI vs AI (stop)*

                    # ------------------------------------------------*

                    elif event.key == pygame.K_SPACE:

                        self.ai_vs_ai_stop = True

                elif (

                    event.type

                    == pygame.MOUSEBUTTONDOWN

                    and event.button == 1

                ):

                    self.human_move(

                        event.pos

                    )

            # --------------------------------------------------------*

            # AI turn*

            # --------------------------------------------------------*

            if (

                not self.game.game_over

                and

                not self.ai_vs_ai_running

                and

                self.game.current_player

                == self.game.bot

            ):

                self.ai_move()

            self.draw()

            self.clock.tick(60)

        pygame.quit()





# ================================================================*

# MAIN*

# ================================================================*

def main():

    # Default = hard*

    level = "hard"

    if len(sys.argv) > 1:

        requested = (

            sys.argv[1].lower()

        )

        if requested in LEVEL_CONFIG:

            level = requested

    print("=" * 70)

    print(

        "GOMOKU AI"

    )

    print("=" * 70)

    print(

        f"Device: {DEVICE}"

    )

    if DEVICE.type == "cuda":

        print(

            f"GPU: "

            f"{torch.cuda.get_device_name(0)}"

        )

    print()

    print(

        "Controls:"

    )

    print(

        "  Left click = place stone"

    )

    print(

        "  R          = restart"

    )

    print(

        "  1          = Easy"

    )

    print(

        "  2          = Medium"

    )

    print(

        "  3          = Hard"

    )

    print(

        "  ESC        = quit"

    )

    print("=" * 70)

    ui = GomokuUI(

        level

    )

    ui.run()





if __name__ == "__main__":

    main()
