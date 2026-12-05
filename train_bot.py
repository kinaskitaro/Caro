import argparse
import os
import shutil
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from gomoku_env import GomokuEnv, GRID_SIZE


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True

print("=" * 70)
print("GOMOKU DQN TRAINER")
print("=" * 70)
print(f"Device: {DEVICE}")

if DEVICE.type == "cuda":
    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

print(
    f"PyTorch: {torch.__version__}"
)
print("=" * 70)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# RESIDUAL BLOCK
# ============================================================

class ResidualBlock(nn.Module):

    def __init__(self, channels=96):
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

        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(
            out,
            inplace=True,
        )

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity

        out = F.relu(
            out,
            inplace=True,
        )

        return out


# ============================================================
# GOMOKU DUELING DQN
# ============================================================

class GomokuDQN(nn.Module):

    def __init__(
        self,
        grid_size=GRID_SIZE,
    ):
        super().__init__()

        self.grid_size = grid_size

        # ----------------------------------------------------
        # Stem
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Residual tower
        # ----------------------------------------------------

        self.residual_blocks = nn.Sequential(
            ResidualBlock(96),
            ResidualBlock(96),
            ResidualBlock(96),
            ResidualBlock(96),
            ResidualBlock(96),
            ResidualBlock(96),
        )

        # ----------------------------------------------------
        # Trunk
        # ----------------------------------------------------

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

        hidden_size = 256

        # ----------------------------------------------------
        # Value stream
        # ----------------------------------------------------

        self.value_conv = nn.Conv2d(
            64,
            32,
            kernel_size=1,
        )

        self.value_fc = nn.Sequential(
            nn.Linear(
                32 * grid_size * grid_size,
                hidden_size,
            ),
            nn.ReLU(inplace=True),
            nn.Linear(
                hidden_size,
                1,
            ),
        )

        # ----------------------------------------------------
        # Advantage stream
        # ----------------------------------------------------

        self.advantage_conv = nn.Conv2d(
            64,
            32,
            kernel_size=1,
        )

        self.advantage_fc = nn.Sequential(
            nn.Linear(
                32 * grid_size * grid_size,
                hidden_size,
            ),
            nn.ReLU(inplace=True),
            nn.Linear(
                hidden_size,
                grid_size * grid_size,
            ),
        )

        self._initialize_weights()

    # ========================================================
    # WEIGHT INIT
    # ========================================================

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(
                module,
                nn.Conv2d,
            ):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

                if module.bias is not None:
                    nn.init.zeros_(
                        module.bias
                    )

            elif isinstance(
                module,
                nn.Linear,
            ):
                nn.init.kaiming_uniform_(
                    module.weight,
                    a=np.sqrt(5),
                )

                if module.bias is not None:
                    nn.init.zeros_(
                        module.bias
                    )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(self, x):

        x = self.stem(x)

        x = self.residual_blocks(x)

        x = self.trunk(x)

        # ----------------------------------------------------
        # Value
        # ----------------------------------------------------

        value = self.value_conv(x)

        value = value.flatten(
            start_dim=1
        )

        value = self.value_fc(value)

        # ----------------------------------------------------
        # Advantage
        # ----------------------------------------------------

        advantage = self.advantage_conv(x)

        advantage = advantage.flatten(
            start_dim=1
        )

        advantage = self.advantage_fc(
            advantage
        )

        # ----------------------------------------------------
        # Dueling aggregation
        # ----------------------------------------------------

        q = (
            value
            + advantage
            - advantage.mean(
                dim=1,
                keepdim=True,
            )
        )

        return q


# ============================================================
# SYMMETRY TRANSFORMS
# ============================================================

def transform_state_action(
    state,
    action,
    mode,
):
    """
    Apply one of the 8 Gomoku board symmetries.

    mode:
        0..7

    Returns:
        transformed_state,
        transformed_action
    """

    board_r = action // GRID_SIZE
    board_c = action % GRID_SIZE

    transformed = state

    # --------------------------------------------------------
    # Rotation
    # --------------------------------------------------------

    rotation = mode % 4

    if rotation:
        transformed = np.rot90(
            transformed,
            k=rotation,
            axes=(0, 1),
        )

    # --------------------------------------------------------
    # Reflection
    # --------------------------------------------------------

    if mode >= 4:
        transformed = np.flip(
            transformed,
            axis=1,
        )

    transformed = np.ascontiguousarray(
        transformed,
        dtype=np.float32,
    )

    # --------------------------------------------------------
    # Transform action
    # --------------------------------------------------------

    r = board_r
    c = board_c

    for _ in range(rotation):
        r, c = c, GRID_SIZE - 1 - r

    if mode >= 4:
        c = GRID_SIZE - 1 - c

    transformed_action = (
        r * GRID_SIZE + c
    )

    return (
        transformed,
        int(transformed_action),
    )


def transform_state(
    state,
    mode,
):
    """
    Apply the same spatial symmetry to state.
    """

    transformed = state

    rotation = mode % 4

    if rotation:
        transformed = np.rot90(
            transformed,
            k=rotation,
            axes=(0, 1),
        )

    if mode >= 4:
        transformed = np.flip(
            transformed,
            axis=1,
        )

    return np.ascontiguousarray(
        transformed,
        dtype=np.float32,
    )


# ============================================================
# PRIORITIZED REPLAY
# ============================================================

class PrioritizedReplay:

    def __init__(
        self,
        capacity,
        alpha=0.6,
    ):
        self.capacity = int(capacity)

        self.alpha = float(alpha)

        self.position = 0
        self.size = 0

        # ----------------------------------------------------
        # Compact storage
        # ----------------------------------------------------

        self.states = np.zeros(
            (
                self.capacity,
                GRID_SIZE,
                GRID_SIZE,
                3,
            ),
            dtype=np.uint8,
        )

        self.next_states = np.zeros(
            (
                self.capacity,
                GRID_SIZE,
                GRID_SIZE,
                3,
            ),
            dtype=np.uint8,
        )

        self.actions = np.zeros(
            self.capacity,
            dtype=np.int64,
        )

        self.rewards = np.zeros(
            self.capacity,
            dtype=np.float32,
        )

        self.dones = np.zeros(
            self.capacity,
            dtype=np.float32,
        )

        self.n_steps = np.ones(
            self.capacity,
            dtype=np.int64,
        )

        self.priorities = np.zeros(
            self.capacity,
            dtype=np.float32,
        )

        self.max_priority = 1.0

    # ========================================================
    # ADD
    # ========================================================

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        n_steps=1,
    ):

        idx = self.position

        self.states[idx] = np.asarray(
            state * 255.0,
            dtype=np.uint8,
        )

        self.next_states[idx] = np.asarray(
            next_state * 255.0,
            dtype=np.uint8,
        )

        self.actions[idx] = int(action)

        self.rewards[idx] = float(
            reward
        )

        self.dones[idx] = float(
            done
        )

        self.n_steps[idx] = int(
            n_steps
        )

        self.priorities[idx] = (
            self.max_priority
        )

        self.position = (
            self.position + 1
        ) % self.capacity

        self.size = min(
            self.size + 1,
            self.capacity,
        )

    # ========================================================
    # SAMPLE
    # ========================================================

    def sample(
        self,
        batch_size,
        beta,
    ):

        if self.size < batch_size:
            return None

        priorities = self.priorities[
            :self.size
        ]

        scaled = np.power(
            np.maximum(
                priorities,
                1e-6,
            ),
            self.alpha,
        )

        total = scaled.sum()

        if (
            not np.isfinite(total)
            or total <= 0
        ):
            probabilities = np.full(
                self.size,
                1.0 / self.size,
                dtype=np.float64,
            )
        else:
            probabilities = (
                scaled / total
            )

        indices = np.random.choice(
            self.size,
            size=batch_size,
            replace=False,
            p=probabilities,
        )

        weights = np.power(
            self.size
            * probabilities[indices],
            -beta,
        )

        weights /= weights.max()

        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
            self.n_steps[indices],
            weights.astype(
                np.float32
            ),
            indices,
        )

    # ========================================================
    # UPDATE PRIORITIES
    # ========================================================

    def update_priorities(
        self,
        indices,
        priorities,
    ):

        priorities = np.asarray(
            priorities,
            dtype=np.float32,
        )

        priorities = np.maximum(
            priorities,
            1e-6,
        )

        self.priorities[
            indices
        ] = priorities

        maximum = float(
            priorities.max()
        )

        if maximum > self.max_priority:
            self.max_priority = maximum

    # ========================================================
    # LEN
    # ========================================================

    def __len__(self):
        return self.size

    # ========================================================
    # STATE DICT
    # ========================================================

    def state_dict(self):

        return {
            "capacity": self.capacity,
            "alpha": self.alpha,
            "position": self.position,
            "size": self.size,
            "states": self.states[:self.size].copy(),
            "next_states": self.next_states[
                :self.size
            ].copy(),
            "actions": self.actions[
                :self.size
            ].copy(),
            "rewards": self.rewards[
                :self.size
            ].copy(),
            "dones": self.dones[
                :self.size
            ].copy(),
            "n_steps": self.n_steps[
                :self.size
            ].copy(),
            "priorities": self.priorities[
                :self.size
            ].copy(),
            "max_priority": self.max_priority,
        }

    # ========================================================
    # LOAD STATE
    # ========================================================

    def load_state_dict(
        self,
        data,
    ):

        saved_capacity = int(
            data["capacity"]
        )

        if saved_capacity != self.capacity:
            print(
                "Warning: replay capacity differs."
            )

        size = min(
            int(data["size"]),
            self.capacity,
        )

        self.position = (
            int(data["position"])
            % self.capacity
        )

        self.size = size

        self.states[
            :size
        ] = data["states"][:size]

        self.next_states[
            :size
        ] = data["next_states"][:size]

        self.actions[
            :size
        ] = data["actions"][:size]

        self.rewards[
            :size
        ] = data["rewards"][:size]

        self.dones[
            :size
        ] = data["dones"][:size]

        self.n_steps[
            :size
        ] = data["n_steps"][:size]

        self.priorities[
            :size
        ] = data["priorities"][:size]

        self.max_priority = float(
            data.get(
                "max_priority",
                1.0,
            )
        )


# ============================================================
# N-STEP BUFFER
# ============================================================

class NStepBuffer:

    def __init__(
        self,
        n_step,
        gamma,
    ):
        self.n_step = int(
            n_step
        )

        self.gamma = float(
            gamma
        )

        self.buffer = deque()

    # ========================================================
    # CLEAR
    # ========================================================

    def clear(self):
        self.buffer.clear()

    # ========================================================
    # ADD
    # ========================================================

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        done,
    ):

        self.buffer.append(
            (
                state,
                action,
                float(reward),
                next_state,
                bool(done),
            )
        )

        outputs = []

        # ----------------------------------------------------
        # Produce normal n-step transition
        # ----------------------------------------------------

        if len(self.buffer) >= self.n_step:
            outputs.append(
                self._build(
                    self.n_step
                )
            )

            self.buffer.popleft()

        # ----------------------------------------------------
        # Flush terminal episode
        # ----------------------------------------------------

        if done:

            while self.buffer:

                outputs.append(
                    self._build(
                        len(self.buffer)
                    )
                )

                self.buffer.popleft()

        return outputs

    # ========================================================
    # BUILD
    # ========================================================

    def _build(
        self,
        length,
    ):
        """
        Zero-sum perspective-aware n-step return.
    
        Since perspective switches after every move:
            R = r0
                - gamma*r1
                + gamma²*r2
                ...
    
        Bootstrap sign:
            (-1)^n
        """
        first = self.buffer[0]
    
        state = first[0]
        action = first[1]
    
        total_reward = 0.0
        discount = 1.0
    
        last_next_state = first[3]
        done = False
        actual_steps = 0
    
        for i in range(length):
            (
                _state,
                _action,
                reward,
                next_state,
                transition_done,
            ) = self.buffer[i]
    
            if i % 2 == 0:
                total_reward += discount * reward
            else:
                total_reward -= discount * reward
    
            last_next_state = next_state
            actual_steps += 1
    
            if transition_done:
                done = True
                break
            
            discount *= self.gamma
    
        return (
            state,
            action,
            total_reward,
            last_next_state,
            done,
            actual_steps,
        )


# ============================================================
# LEVEL CONFIG
# ============================================================

LEVELS = {

    "easy": {
        "steps": 100_000,

        "batch_size": 128,

        "gamma": 0.985,

        "learning_rate": 3e-4,

        "epsilon_start": 1.0,

        "epsilon_end": 0.10,

        "epsilon_decay": 70_000,

        "random_floor": 0.08,

        "radius": 2,

        "target_update": 4_000,

        "learning_starts": 3_000,

        "train_every": 2,

        "replay_capacity": 250_000,

        "n_step": 3,

        "per_alpha": 0.6,

        "per_beta_start": 0.4,

        "per_beta_end": 1.0,
    },

    "medium": {
        "steps": 300_000,

        "batch_size": 128,

        "gamma": 0.992,

        "learning_rate": 2e-4,

        "epsilon_start": 1.0,

        "epsilon_end": 0.05,

        "epsilon_decay": 220_000,

        "random_floor": 0.03,

        "radius": 3,

        "target_update": 5_000,

        "learning_starts": 5_000,

        "train_every": 2,

        "replay_capacity": 400_000,

        "n_step": 3,

        "per_alpha": 0.6,

        "per_beta_start": 0.4,

        "per_beta_end": 1.0,
    },

    "hard": {
        "steps": 1_000_000,

        "batch_size": 128,

        "gamma": 0.997,

        "learning_rate": 1.5e-4,

        "epsilon_start": 1.0,

        "epsilon_end": 0.02,

        "epsilon_decay": 700_000,

        "random_floor": 0.01,

        "radius": 4,

        "target_update": 7_500,

        "learning_starts": 8_000,

        "train_every": 2,

        "replay_capacity": 750_000,

        "n_step": 4,

        "per_alpha": 0.6,

        "per_beta_start": 0.4,

        "per_beta_end": 1.0,
    },
}


# ============================================================
# TRAINER
# ============================================================

class Trainer:

    def __init__(
        self,
        level,
        seed=42,
        resume=None,
    ):

        self.level = level
        self.cfg = LEVELS[level]

        seed_everything(seed)

        self.seed = seed

        # ----------------------------------------------------
        # Environment
        # ----------------------------------------------------

        self.env = GomokuEnv()

        # ----------------------------------------------------
        # Networks
        # ----------------------------------------------------

        self.policy_net = GomokuDQN().to(
            DEVICE
        )

        self.target_net = GomokuDQN().to(
            DEVICE
        )

        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

        self.target_net.eval()

        # Target never receives gradients.
        for param in self.target_net.parameters():
            param.requires_grad_(False)

        # ----------------------------------------------------
        # Optimizer
        # ----------------------------------------------------

        self.optimizer = optim.AdamW(
            self.policy_net.parameters(),
            lr=self.cfg[
                "learning_rate"
            ],
            weight_decay=1e-4,
        )

        # ----------------------------------------------------
        # AMP
        #
        # Compatible with the PyTorch version currently
        # used by the project.
        # ----------------------------------------------------

        self.scaler = torch.cuda.amp.GradScaler(
            enabled=(
                DEVICE.type == "cuda"
            )
        )

        # ----------------------------------------------------
        # Replay
        # ----------------------------------------------------

        self.replay = PrioritizedReplay(
            capacity=self.cfg[
                "replay_capacity"
            ],
            alpha=self.cfg[
                "per_alpha"
            ],
        )

        # ----------------------------------------------------
        # N-step
        # ----------------------------------------------------

        self.nstep = NStepBuffer(
            n_step=self.cfg[
                "n_step"
            ],
            gamma=self.cfg[
                "gamma"
            ],
        )

        # ----------------------------------------------------
        # Counters
        # ----------------------------------------------------

        self.global_step = 0
        self.episodes = 0
        self.updates = 0

        self.best_eval = 0.0

        self.current_loss = 0.0

        self.episode_reward = 0.0

        self.reward_history = deque(
            maxlen=100
        )

        # ----------------------------------------------------
        # Resume
        # ----------------------------------------------------

        if resume:
            self.load_checkpoint(
                resume
            )

    # ========================================================
    # EPSILON
    # ========================================================

    def epsilon(self):

        start = self.cfg[
            "epsilon_start"
        ]

        end = self.cfg[
            "epsilon_end"
        ]

        decay = self.cfg[
            "epsilon_decay"
        ]

        floor = self.cfg[
            "random_floor"
        ]

        progress = min(
            self.global_step
            / max(decay, 1),
            1.0,
        )

        value = (
            start
            + (end - start)
            * progress
        )

        return max(
            float(floor),
            float(value),
        )

    # ========================================================
    # PER BETA
    # ========================================================

    def per_beta(self):

        # Slowly increase beta toward 1.
        progress = min(
            self.global_step / max(
                self.cfg[
                    "steps"
                ],
                1,
            ),
            1.0,
        )

        start = self.cfg[
            "per_beta_start"
        ]

        end = self.cfg[
            "per_beta_end"
        ]

        return (
            start
            + (end - start)
            * progress
        )

    # ========================================================
    # SELECT ACTION
    # ========================================================

    @torch.no_grad()
    def select_action(
        self,
        state,
        valid_actions,
        epsilon=None,
    ):
        """
        Select action using epsilon-greedy.

        IMPORTANT:
            BatchNorm is kept in evaluation mode during
            single-state inference.

        This prevents each single board position from updating
        BatchNorm running statistics.
        """

        if not valid_actions:
            raise RuntimeError(
                "No valid actions available."
            )

        if epsilon is None:
            epsilon = self.epsilon()

        # ----------------------------------------------------
        # Exploration
        # ----------------------------------------------------

        if random.random() < epsilon:
            return int(
                random.choice(
                    valid_actions
                )
            )

        # ----------------------------------------------------
        # Preserve current mode
        # ----------------------------------------------------

        was_training = (
            self.policy_net.training
        )

        # ----------------------------------------------------
        # IMPORTANT:
        # BatchNorm must use stable running statistics.
        # ----------------------------------------------------

        self.policy_net.eval()

        try:

            state_tensor = torch.from_numpy(
                np.ascontiguousarray(
                    state,
                    dtype=np.float32,
                )
            ).permute(
                2,
                0,
                1,
            ).unsqueeze(0).to(
                DEVICE,
                non_blocking=True,
            )

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=(
                    torch.float16
                    if DEVICE.type == "cuda"
                    else torch.bfloat16
                ),
                enabled=(
                    DEVICE.type == "cuda"
                ),
            ):

                q_values = (
                    self.policy_net(
                        state_tensor
                    )
                )[0]

            valid_tensor = torch.as_tensor(
                valid_actions,
                dtype=torch.long,
                device=DEVICE,
            )

            valid_q = q_values[
                valid_tensor
            ]

            best_index = int(
                torch.argmax(
                    valid_q
                ).item()
            )

            action = int(
                valid_actions[
                    best_index
                ]
            )

            return action

        finally:

            self.policy_net.train(
                was_training
            )

    # ========================================================
    # STORE TRANSITION
    # ========================================================

    def _store_item(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        n_steps,
    ):

        # ----------------------------------------------------
        # Original
        # ----------------------------------------------------

        self.replay.add(
            state,
            action,
            reward,
            next_state,
            done,
            n_steps,
        )

        # ----------------------------------------------------
        # Symmetry augmentation
        #
        # 50% probability.
        # ----------------------------------------------------

        if random.random() < 0.5:

            mode = random.randrange(
                8
            )

            (
                transformed_state,
                transformed_action,
            ) = transform_state_action(
                state,
                action,
                mode,
            )

            transformed_next = (
                transform_state(
                    next_state,
                    mode,
                )
            )

            self.replay.add(
                transformed_state,
                transformed_action,
                reward,
                transformed_next,
                done,
                n_steps,
            )

    # ========================================================
    # TRAIN STEP
    # ========================================================

    def train_step(self):

        batch = self.replay.sample(
            self.cfg[
                "batch_size"
            ],
            self.per_beta(),
        )

        if batch is None:
            return None

        (
            states_np,
            actions_np,
            rewards_np,
            next_states_np,
            dones_np,
            n_steps_np,
            weights_np,
            indices,
        ) = batch

        # ----------------------------------------------------
        # Convert to tensors
        # ----------------------------------------------------

        states = torch.from_numpy(
            states_np
        ).permute(
            0,
            3,
            1,
            2,
        ).to(
            DEVICE,
            dtype=torch.float32,
            non_blocking=True,
        ) / 255.0

        next_states = torch.from_numpy(
            next_states_np
        ).permute(
            0,
            3,
            1,
            2,
        ).to(
            DEVICE,
            dtype=torch.float32,
            non_blocking=True,
        ) / 255.0

        actions = torch.from_numpy(
            actions_np
        ).to(
            DEVICE,
            dtype=torch.long,
            non_blocking=True,
        )

        rewards = torch.from_numpy(
            rewards_np
        ).to(
            DEVICE,
            dtype=torch.float32,
            non_blocking=True,
        )

        dones = torch.from_numpy(
            dones_np
        ).to(
            DEVICE,
            dtype=torch.float32,
            non_blocking=True,
        )

        n_steps = torch.from_numpy(
            n_steps_np
        ).to(
            DEVICE,
            dtype=torch.float32,
            non_blocking=True,
        )

        weights = torch.from_numpy(
            weights_np
        ).to(
            DEVICE,
            dtype=torch.float32,
            non_blocking=True,
        )

        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=(
                torch.float16
                if DEVICE.type == "cuda"
                else torch.bfloat16
            ),
            enabled=(
                DEVICE.type == "cuda"
            ),
        ):

            # -----------------------------------------------
            # Current Q
            # -----------------------------------------------

            q_values = self.policy_net(
                states
            )

            current_q = q_values.gather(
                1,
                actions.unsqueeze(1),
            ).squeeze(1)

            # -----------------------------------------------
            # Double DQN
            #
            # Policy selects action.
            # Target evaluates action.
            # -----------------------------------------------

            with torch.no_grad():

                next_policy_q = (
                    self.policy_net(
                        next_states
                    )
                )

                # -------------------------------------------
                # Legal-action mask
                #
                # Channel 0 = empty.
                # -------------------------------------------

                next_valid_mask = (
                    next_states[:, 0]
                    .reshape(
                        next_states.size(0),
                        -1,
                    )
                    > 0.5
                )

                # Terminal states do not bootstrap.
                # Avoid all -inf argmax anyway.
                terminal_mask = (
                    dones > 0.5
                ).unsqueeze(1)

                next_valid_mask = torch.where(
                    terminal_mask,
                    torch.ones_like(
                        next_valid_mask,
                        dtype=torch.bool,
                    ),
                    next_valid_mask,
                )

                masked_next_policy_q = (
                    next_policy_q.masked_fill(
                        ~next_valid_mask,
                        -torch.inf,
                    )
                )

                next_actions = (
                    masked_next_policy_q.argmax(
                        dim=1
                    )
                )

                # -------------------------------------------
                # Target network evaluation
                # -------------------------------------------

                next_target_q = (
                    self.target_net(
                        next_states
                    )
                    .gather(
                        1,
                        next_actions.unsqueeze(
                            1
                        ),
                    )
                    .squeeze(1)
                )

                # -------------------------------------------
                # N-step gamma
                # -------------------------------------------

                gamma_n = (
                    self.cfg["gamma"]
                    ** n_steps
                )

                # -------------------------------------------
                # Perspective sign
                #
                # odd number of transitions:
                #     opponent perspective
                #
                # even:
                #     same perspective
                # -------------------------------------------

                signs = torch.where(
                    (
                        n_steps.long()
                        % 2
                    ) == 0,
                    torch.ones_like(
                        gamma_n
                    ),
                    -torch.ones_like(
                        gamma_n
                    ),
                )

                target_q = (
                    rewards
                    + (
                        1.0 - dones
                    )
                    * signs
                    * gamma_n
                    * next_target_q
                )

            # -----------------------------------------------
            # TD error
            # -----------------------------------------------

            td_error = (
                current_q
                - target_q
            )

            # -----------------------------------------------
            # Huber loss
            # -----------------------------------------------

            element_loss = F.smooth_l1_loss(
                current_q,
                target_q,
                reduction="none",
            )

            loss = (
                element_loss
                * weights
            ).mean()

        # ----------------------------------------------------
        # Optimizer
        # ----------------------------------------------------

        self.optimizer.zero_grad(
            set_to_none=True
        )

        self.scaler.scale(
            loss
        ).backward()

        # ----------------------------------------------------
        # Gradient clipping
        # ----------------------------------------------------

        self.scaler.unscale_(
            self.optimizer
        )

        torch.nn.utils.clip_grad_norm_(
            self.policy_net.parameters(),
            max_norm=5.0,
        )

        self.scaler.step(
            self.optimizer
        )

        self.scaler.update()

        # ----------------------------------------------------
        # Update priorities
        # ----------------------------------------------------

        new_priorities = (
            td_error.detach()
            .abs()
            .float()
            .cpu()
            .numpy()
            + 1e-6
        )

        self.replay.update_priorities(
            indices,
            new_priorities,
        )

        self.updates += 1

        # ----------------------------------------------------
        # Target network
        # ----------------------------------------------------

        if (
            self.global_step
            % self.cfg[
                "target_update"
            ]
            == 0
        ):
            self.target_net.load_state_dict(
                self.policy_net.state_dict()
            )

            self.target_net.eval()

        self.current_loss = float(
            loss.detach()
            .float()
            .item()
        )

        return self.current_loss

    # ========================================================
    # CHECKPOINT
    # ========================================================

    def save_checkpoint(
        self,
        path,
    ):

        os.makedirs(
            os.path.dirname(path)
            or ".",
            exist_ok=True,
        )

        checkpoint = {
            "policy_net": (
                self.policy_net.state_dict()
            ),

            "target_net": (
                self.target_net.state_dict()
            ),

            "optimizer": (
                self.optimizer.state_dict()
            ),

            "scaler": (
                self.scaler.state_dict()
            ),

            "global_step": (
                self.global_step
            ),

            "episodes": (
                self.episodes
            ),

            "updates": (
                self.updates
            ),

            "level": (
                self.level
            ),

            "config": (
                self.cfg
            ),

            "best_eval": (
                self.best_eval
            ),

            "seed": (
                self.seed
            ),

            # RNG
            "python_rng": (
                random.getstate()
            ),

            "numpy_rng": (
                np.random.get_state()
            ),

            "torch_rng": (
                torch.get_rng_state()
            ),
        }

        # ----------------------------------------------------
        # CUDA RNG
        # ----------------------------------------------------

        if torch.cuda.is_available():

            checkpoint[
                "cuda_rng"
            ] = torch.cuda.get_rng_state_all()

        # ----------------------------------------------------
        # Replay
        #
        # Saving 750k transitions can make checkpoint files
        # very large. Enabled because true resume quality
        # matters for Hard.
        # ----------------------------------------------------

        checkpoint[
            "replay"
        ] = self.replay.state_dict()

        torch.save(
            checkpoint,
            path,
        )

    # ========================================================
    # LOAD CHECKPOINT
    # ========================================================

    def load_checkpoint(
        self,
        path,
    ):

        print()
        print(
            f"Loading checkpoint: {path}"
        )

        checkpoint = torch.load(
            path,
            map_location=DEVICE,
            weights_only=False,
        )

        self.policy_net.load_state_dict(
            checkpoint[
                "policy_net"
            ]
        )

        self.target_net.load_state_dict(
            checkpoint[
                "target_net"
            ]
        )

        self.optimizer.load_state_dict(
            checkpoint[
                "optimizer"
            ]
        )

        if "scaler" in checkpoint:
            self.scaler.load_state_dict(
                checkpoint[
                    "scaler"
                ]
            )

        self.global_step = int(
            checkpoint.get(
                "global_step",
                0,
            )
        )

        self.episodes = int(
            checkpoint.get(
                "episodes",
                0,
            )
        )

        self.updates = int(
            checkpoint.get(
                "updates",
                0,
            )
        )

        self.best_eval = float(
            checkpoint.get(
                "best_eval",
                0.0,
            )
        )

        # ----------------------------------------------------
        # Replay
        # ----------------------------------------------------

        if "replay" in checkpoint:

            print(
                "Restoring replay buffer..."
            )

            self.replay.load_state_dict(
                checkpoint[
                    "replay"
                ]
            )

            print(
                f"Replay restored: "
                f"{len(self.replay):,}"
            )

        else:

            print(
                "No replay buffer found."
            )

        # ----------------------------------------------------
        # RNG
        # ----------------------------------------------------

        try:

            if "python_rng" in checkpoint:
                random.setstate(
                    checkpoint[
                        "python_rng"
                    ]
                )

            if "numpy_rng" in checkpoint:
                np.random.set_state(
                    checkpoint[
                        "numpy_rng"
                    ]
                )

            if "torch_rng" in checkpoint:
                torch.set_rng_state(
                    checkpoint[
                        "torch_rng"
                    ]
                )

            if (
                torch.cuda.is_available()
                and
                "cuda_rng" in checkpoint
            ):
                torch.cuda.set_rng_state_all(
                    checkpoint[
                        "cuda_rng"
                    ]
                )

        except Exception as exc:

            print(
                f"Warning: RNG restore failed: "
                f"{exc}"
            )

        # ----------------------------------------------------
        # Modes
        # ----------------------------------------------------

        self.policy_net.train()

        self.target_net.eval()

        print(
            f"Resume step: "
            f"{self.global_step:,}"
        )

        print(
            f"Episodes: "
            f"{self.episodes:,}"
        )

        print(
            f"Updates: "
            f"{self.updates:,}"
        )

        print()

    # ========================================================
    # TRAIN
    # ========================================================

    def train(
        self,
        total_steps=None,
        checkpoint_every=25_000,
        log_every=1_000,
    ):

        if total_steps is None:

            target_end = self.cfg[
                "steps"
            ]

        else:

            target_end = (
                self.global_step
                + int(total_steps)
            )

        final_path = (
            f"models/"
            f"bot_{self.level}.pth"
        )

        # Track a previous checkpoint so we can evaluate old vs new after training
        prev_backup = None

        if os.path.exists(final_path):

            prev_backup = (
                f"models/bot_{self.level}_pretrain.pth"
            )

            shutil.copy2(
                final_path,
                prev_backup,
            )

        os.makedirs(
            "models",
            exist_ok=True,
        )

        start_time = time.time()

        last_log_time = start_time

        last_log_step = (
            self.global_step
        )

        episode_reward = 0.0

        # ----------------------------------------------------
        # Start fresh environment
        # ----------------------------------------------------

        state = self.env.reset()

        self.nstep.clear()

        print(
            f"Training level: "
            f"{self.level.upper()}"
        )

        print(
            f"Target steps: "
            f"{target_end:,}"
        )

        print(
            f"Current step: "
            f"{self.global_step:,}"
        )

        print(
            f"Learning starts: "
            f"{self.cfg['learning_starts']:,}"
        )

        print(
            f"Replay capacity: "
            f"{self.cfg['replay_capacity']:,}"
        )

        print(
            f"Radius: "
            f"{self.cfg['radius']}"
        )

        print(
            f"N-step: "
            f"{self.cfg['n_step']}"
        )

        print()

        # ----------------------------------------------------
        # Main loop
        # ----------------------------------------------------

        while (
            self.global_step
            < target_end
        ):

            valid_actions = (
                self.env
                .get_valid_actions_masked(
                    self.cfg[
                        "radius"
                    ]
                )
            )

            action = self.select_action(
                state,
                valid_actions,
                epsilon=self.epsilon(),
            )

            (
                next_state,
                reward,
                done,
                info,
            ) = self.env.step(
                action
            )

            episode_reward += reward

            # ------------------------------------------------
            # N-step
            # ------------------------------------------------

            transitions = self.nstep.add(
                state,
                action,
                reward,
                next_state,
                done,
            )

            for transition in transitions:

                (
                    s,
                    a,
                    r,
                    ns,
                    d,
                    n,
                ) = transition

                self._store_item(
                    s,
                    a,
                    r,
                    ns,
                    d,
                    n,
                )

            state = next_state

            self.global_step += 1

            # ------------------------------------------------
            # Learning
            # ------------------------------------------------

            if (
                self.global_step
                >= self.cfg[
                    "learning_starts"
                ]
                and
                self.global_step
                % self.cfg[
                    "train_every"
                ]
                == 0
                and
                len(self.replay)
                >= self.cfg[
                    "batch_size"
                ]
            ):

                self.train_step()

            # ------------------------------------------------
            # Episode finished
            # ------------------------------------------------

            if done:

                self.episodes += 1

                self.reward_history.append(
                    episode_reward
                )

                episode_reward = 0.0

                state = self.env.reset()

                self.nstep.clear()

            # ------------------------------------------------
            # Checkpoint
            # ------------------------------------------------

            if (
                self.global_step
                % checkpoint_every
                == 0
            ):

                checkpoint_path = (
                    f"models/"
                    f"bot_{self.level}_"
                    f"{self.global_step}.pth"
                )

                self.save_checkpoint(
                    checkpoint_path
                )

            # ------------------------------------------------
            # Logging
            # ------------------------------------------------

            if (
                self.global_step
                % log_every
                == 0
            ):

                now = time.time()

                elapsed = (
                    now - start_time
                )

                delta_steps = (
                    self.global_step
                    - last_log_step
                )

                delta_time = (
                    now - last_log_time
                )

                if delta_time > 0:

                    speed = (
                        delta_steps
                        / delta_time
                    )

                else:

                    speed = 0.0

                remaining = max(
                    target_end
                    - self.global_step,
                    0,
                )

                if speed > 0:

                    eta_seconds = (
                        remaining
                        / speed
                    )

                else:

                    eta_seconds = 0.0

                if self.reward_history:

                    reward100 = float(
                        np.mean(
                            self.reward_history
                        )
                    )

                else:

                    reward100 = 0.0

                progress = (
                    self.global_step
                    / max(
                        target_end,
                        1,
                    )
                )

                percent = (
                    progress * 100.0
                )

                print(
                    f"{self.global_step:>9,} / "
                    f"{target_end:,} | "
                    f"{percent:6.2f}% | "
                    f"episodes "
                    f"{self.episodes:>6,} | "
                    f"epsilon "
                    f"{self.epsilon():.3f} | "
                    f"loss "
                    f"{self.current_loss:.6f} | "
                    f"reward100 "
                    f"{reward100:+.4f} | "
                    f"replay "
                    f"{len(self.replay):>7,} | "
                    f"{speed:6.1f} steps/s | "
                    f"ETA "
                    f"{self._format_time(eta_seconds)}"
                )

                last_log_step = (
                    self.global_step
                )

                last_log_time = now

        # ----------------------------------------------------
        # Final model
        # ----------------------------------------------------

        self.save_checkpoint(
            final_path
        )

        elapsed = (
            time.time()
            - start_time
        )

        print()
        print("=" * 70)
        print(
            f"TRAINING COMPLETE: "
            f"{self.level.upper()}"
        )
        print("=" * 70)
        print(
            f"Steps: "
            f"{self.global_step:,}"
        )
        print(
            f"Episodes: "
            f"{self.episodes:,}"
        )
        print(
            f"Updates: "
            f"{self.updates:,}"
        )
        print(
            f"Replay: "
            f"{len(self.replay):,}"
        )
        print(
            f"Time: "
            f"{self._format_time(elapsed)}"
        )
        print(
            f"Model: "
            f"{final_path}"
        )
        print("=" * 70)

        # ----------------------------------------------------
        # Post-training self-play evaluation (old vs new)
        # ----------------------------------------------------

        if prev_backup is not None and os.path.exists(prev_backup):

            evaluate_models(
                prev_backup,
                final_path,
                games=50,
            )

            try:

                os.remove(prev_backup)

            except OSError:

                pass

        else:

            print()

            print("Evaluation skipped: no previous checkpoint to compare against.")

    # ========================================================
    # FORMAT TIME
    # ========================================================

    @staticmethod
    def _format_time(
        seconds
    ):

        seconds = max(
            0,
            int(seconds),
        )

        hours = (
            seconds // 3600
        )

        minutes = (
            seconds % 3600
        ) // 60

        secs = (
            seconds % 60
        )

        if hours > 0:

            return (
                f"{hours}h "
                f"{minutes:02d}m "
                f"{secs:02d}s"
            )

        if minutes > 0:

            return (
                f"{minutes}m "
                f"{secs:02d}s"
            )

        return f"{secs}s"


# ============================================================
# EVALUATION MOVE
# ============================================================

@torch.no_grad()
def choose_eval_move(
    model,
    env,
    radius,
):
    """
    Deterministic model move.

    BatchNorm uses eval mode.
    """

    valid_actions = (
        env.get_valid_actions_masked(
            radius
        )
    )

    if not valid_actions:
        return None

    was_training = model.training

    model.eval()

    try:

        state = env._get_state()

        state_tensor = torch.from_numpy(
            np.ascontiguousarray(
                state,
                dtype=np.float32,
            )
        ).permute(
            2,
            0,
            1,
        ).unsqueeze(0).to(
            DEVICE
        )

        q_values = model(
            state_tensor
        )[0]

        valid_tensor = torch.as_tensor(
            valid_actions,
            dtype=torch.long,
            device=DEVICE,
        )

        valid_q = q_values[
            valid_tensor
        ]

        index = int(
            torch.argmax(
                valid_q
            ).item()
        )

        return int(
            valid_actions[index]
        )

    finally:

        model.train(
            was_training
        )


# ============================================================
# EVALUATE TWO MODELS
# ============================================================

def evaluate_models(
    checkpoint_a,
    checkpoint_b,
    games=100,
    radius_a=4,
    radius_b=4,
):
    """
    Evaluate model A vs model B.

    First player alternates.
    """

    model_a = GomokuDQN().to(
        DEVICE
    )

    model_b = GomokuDQN().to(
        DEVICE
    )

    checkpoint_a_data = torch.load(
        checkpoint_a,
        map_location=DEVICE,
        weights_only=False,
    )

    checkpoint_b_data = torch.load(
        checkpoint_b,
        map_location=DEVICE,
        weights_only=False,
    )

    model_a.load_state_dict(
        checkpoint_a_data[
            "policy_net"
        ]
    )

    model_b.load_state_dict(
        checkpoint_b_data[
            "policy_net"
        ]
    )

    model_a.eval()
    model_b.eval()

    wins_a = 0
    wins_b = 0
    draws = 0

    print()
    print("=" * 70)
    print("EVALUATION")
    print("=" * 70)

    for game in range(
        games
    ):

        env = GomokuEnv()

        env.reset()

        # ----------------------------------------------------
        # Alternate first player
        # ----------------------------------------------------

        a_is_player_one = (
            game % 2 == 0
        )

        while not env.game_over:

            if env.current_player == 1:

                if a_is_player_one:
                    model = model_a
                    radius = radius_a
                else:
                    model = model_b
                    radius = radius_b

            else:

                if a_is_player_one:
                    model = model_b
                    radius = radius_b
                else:
                    model = model_a
                    radius = radius_a

            action = choose_eval_move(
                model,
                env,
                radius,
            )

            if action is None:
                break

            _, _, done, _ = env.step(
                action
            )

            if done:
                break

        # ----------------------------------------------------
        # Result
        # ----------------------------------------------------

        winner = env.winner

        if winner == "Draw":
            draws += 1

        elif winner == 1:

            if a_is_player_one:
                wins_a += 1
            else:
                wins_b += 1

        elif winner == -1:

            if a_is_player_one:
                wins_b += 1
            else:
                wins_a += 1

        if (
            (game + 1) % 10 == 0
            or
            game == 0
        ):

            print(
                f"Game "
                f"{game + 1:>4}/{games} | "
                f"A {wins_a:>3} | "
                f"B {wins_b:>3} | "
                f"Draw {draws:>3}"
            )

    total = max(
        games,
        1,
    )

    print()
    print(
        f"A wins: "
        f"{wins_a} "
        f"({wins_a / total * 100:.1f}%)"
    )

    print(
        f"B wins: "
        f"{wins_b} "
        f"({wins_b / total * 100:.1f}%)"
    )

    print(
        f"Draws: "
        f"{draws} "
        f"({draws / total * 100:.1f}%)"
    )

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Gomoku DQN trainer"
        )
    )

    parser.add_argument(
        "--level",
        choices=(
            "easy",
            "medium",
            "hard",
        ),
        default="hard",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help=(
            "Additional training steps. "
            "If omitted, train the full level."
        ),
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=25_000,
    )

    parser.add_argument(
        "--log-every",
        type=int,
        default=1_000,
    )

    parser.add_argument(
        "--eval-a",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--eval-b",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--games",
        type=int,
        default=100,
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    if (
        args.eval_a
        and args.eval_b
    ):

        evaluate_models(
            args.eval_a,
            args.eval_b,
            games=args.games,
        )

        return

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    trainer = Trainer(
        level=args.level,
        seed=args.seed,
        resume=args.resume,
    )

    trainer.train(
        total_steps=args.steps,
        checkpoint_every=(
            args.checkpoint_every
        ),
        log_every=(
            args.log_every
        ),
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()