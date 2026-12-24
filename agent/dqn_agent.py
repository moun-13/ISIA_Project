
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class DQNNetwork(nn.Module):
    """Neural network that estimates Q-values."""

    def __init__(
        self,
        state_dim=48,
        action_dim=18,
        hidden_dim=128
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, state):
        return self.network(state)


class DQNAgent:
    """DQN agent for intelligent signature inspection."""

    def __init__(
        self,
        state_dim=48,
        action_dim=18,
        learning_rate=0.001,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9995,
        min_inspections=3,
        target_update_interval=250,
        device=None
    ):

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma

        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.min_inspections = min_inspections
        self.target_update_interval = target_update_interval

        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Main network
        self.online_network = DQNNetwork(
            state_dim, action_dim
        ).to(self.device)

        # Target network
        self.target_network = DQNNetwork(
            state_dim, action_dim
        ).to(self.device)

        self.update_target_network()
        self.target_network.eval()

        self.optimizer = optim.Adam(
            self.online_network.parameters(),
            lr=learning_rate
        )

        self.steps_done = 0
        self.optimization_steps = 0

    @staticmethod
    def get_action_mask(state, min_inspections=3):
        """
        True means that an action is currently allowed.

        State layout:
        [0:16]   normalized distances
        [16:32]  visited regions
        [32:48]  valid regions
        """

        state = np.asarray(state, dtype=np.float32)

        if state.shape != (48,):
            raise ValueError("State must have shape (48,).")

        visited = state[16:32] > 0.5
        valid = state[32:48] > 0.5

        mask = np.zeros(18, dtype=bool)

        # Available regions: valid and not already inspected
        mask[:16] = valid & ~visited

        required = min(
            min_inspections,
            int(valid.sum())
        )

        # Allow final decisions after enough inspections
        if int(visited.sum()) >= required:
            mask[16:18] = True

        return mask

    def select_action(self, state, explore=True):
        """Epsilon-greedy action selection with action masking."""

        state = np.asarray(state, dtype=np.float32)

        mask = self.get_action_mask(
            state,
            self.min_inspections
        )

        valid_actions = np.flatnonzero(mask)

        if len(valid_actions) == 0:
            raise RuntimeError("No available actions.")

        # Exploration
        if explore and random.random() < self.epsilon:

            action = int(random.choice(valid_actions))

        else:

            state_tensor = torch.as_tensor(
                state,
                dtype=torch.float32,
                device=self.device
            ).unsqueeze(0)

            mask_tensor = torch.as_tensor(
                mask,
                dtype=torch.bool,
                device=self.device
            )

            with torch.no_grad():

                q_values = self.online_network(state_tensor)[0]

                q_values = q_values.masked_fill(
                    ~mask_tensor,
                    -1e9
                )

                action = int(q_values.argmax().item())

        if explore:

            self.steps_done += 1

            self.epsilon = max(
                self.epsilon_min,
                self.epsilon * self.epsilon_decay
            )

        return action

    def update_target_network(self):

        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )

    def optimize(self, replay_buffer, batch_size=64):

        if len(replay_buffer) < batch_size:
            return None

        (
            states,
            actions,
            rewards,
            next_states,
            dones
        ) = replay_buffer.sample(batch_size)

        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Current Q-values
        current_q = self.online_network(states).gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        # Build action masks for next states
        next_masks = np.stack([
            self.get_action_mask(
                state.cpu().numpy(),
                self.min_inspections
            )
            for state in next_states
        ])

        next_masks = torch.as_tensor(
            next_masks,
            dtype=torch.bool,
            device=self.device
        )

        # Target Q-values
        with torch.no_grad():

            next_q_values = self.target_network(next_states)

            next_q_values = next_q_values.masked_fill(
                ~next_masks,
                -1e9
            )

            next_q = next_q_values.max(dim=1).values

            target_q = rewards + (
                self.gamma * next_q * (1 - dones)
            )

        # Huber loss
        loss = F.smooth_l1_loss(
            current_q,
            target_q
        )

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.online_network.parameters(),
            max_norm=10.0
        )

        self.optimizer.step()

        self.optimization_steps += 1

        # Periodic target network synchronization
        if (
            self.optimization_steps
            % self.target_update_interval == 0
        ):
            self.update_target_network()

        return float(loss.item())

    def save(self, path):

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "online_state_dict": self.online_network.state_dict(),
                "target_state_dict": self.target_network.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "steps_done": self.steps_done,
                "optimization_steps": self.optimization_steps
            },
            path
        )

    def load(self, path):

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        self.online_network.load_state_dict(
            checkpoint["online_state_dict"]
        )

        self.target_network.load_state_dict(
            checkpoint["target_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        self.epsilon = checkpoint["epsilon"]
        self.steps_done = checkpoint["steps_done"]
        self.optimization_steps = checkpoint["optimization_steps"]
