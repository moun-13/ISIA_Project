
from collections import deque
import random

import numpy as np
import torch


class ReplayBuffer:
    """
    Experience Replay Memory for ISIA DQN.
    """

    def __init__(self, capacity=50000):

        if capacity <= 0:
            raise ValueError("Capacity must be positive.")

        self.memory = deque(maxlen=capacity)

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        state = np.asarray(state, dtype=np.float32)
        next_state = np.asarray(next_state, dtype=np.float32)

        if state.shape != (48,):
            raise ValueError("State must have shape (48,).")

        if next_state.shape != (48,):
            raise ValueError("Next state must have shape (48,).")

        if not 0 <= int(action) < 18:
            raise ValueError("Invalid action.")

        self.memory.append((
            state.copy(),
            int(action),
            float(reward),
            next_state.copy(),
            bool(done)
        ))

    def sample(self, batch_size):

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if batch_size > len(self.memory):
            raise ValueError("Not enough experiences.")

        batch = random.sample(
            self.memory,
            batch_size
        )

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(
                np.stack(states),
                dtype=torch.float32
            ),
            torch.tensor(
                actions,
                dtype=torch.long
            ),
            torch.tensor(
                rewards,
                dtype=torch.float32
            ),
            torch.tensor(
                np.stack(next_states),
                dtype=torch.float32
            ),
            torch.tensor(
                dones,
                dtype=torch.float32
            )
        )

    def __len__(self):
        return len(self.memory)

    def clear(self):
        self.memory.clear()
