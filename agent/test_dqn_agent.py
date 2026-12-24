
import numpy as np
import torch

from agent.dqn_agent import DQNAgent
from agent.replay_buffer import ReplayBuffer


# Initialize agent
agent = DQNAgent(device="cpu")

# Create an artificial state
state = np.zeros(48, dtype=np.float32)

# All 16 regions are available
state[32:48] = 1.0

# Test Q-value generation
state_tensor = torch.tensor(state).unsqueeze(0)

q_values = agent.online_network(state_tensor)

print("========== DQN TEST ==========")
print("Device:", agent.device)
print("Input shape:", state_tensor.shape)
print("Q-values shape:", q_values.shape)

# Test action selection
action = agent.select_action(state)

print("Selected action:", action)
print("Epsilon:", agent.epsilon)

assert q_values.shape == (1, 18)
assert 0 <= action < 16

# Test action masking
mask = agent.get_action_mask(state)

assert mask[:16].all()
assert not mask[16:18].any()

print("Action masking: SUCCESS")

# Prepare artificial experiences
buffer = ReplayBuffer(capacity=1000)

for i in range(32):

    current_state = np.zeros(48, dtype=np.float32)
    current_state[32:48] = 1.0

    next_state = current_state.copy()
    next_state[16 + i % 16] = 1.0

    buffer.add(
        state=current_state,
        action=i % 16,
        reward=-0.02,
        next_state=next_state,
        done=False
    )

# Test DQN optimization
loss = agent.optimize(
    buffer,
    batch_size=8
)

assert loss is not None
assert np.isfinite(loss)

print("Optimization loss:", loss)
print("DQN optimization: SUCCESS")

print("\nDQN Agent test: SUCCESS!")
