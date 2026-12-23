
import numpy as np

from agent.replay_buffer import ReplayBuffer


buffer = ReplayBuffer(capacity=1000)

state = np.zeros(48, dtype=np.float32)
next_state = np.ones(48, dtype=np.float32)

# Add first experience
buffer.add(
    state=state,
    action=3,
    reward=-0.02,
    next_state=next_state,
    done=False
)

print("Memory size:", len(buffer))

# Add more experiences
for i in range(9):

    buffer.add(
        state=np.random.rand(48).astype(np.float32),
        action=i % 18,
        reward=0.5,
        next_state=np.random.rand(48).astype(np.float32),
        done=(i == 8)
    )

# Sample four experiences
states, actions, rewards, next_states, dones = (
    buffer.sample(4)
)

print("States:", states.shape)
print("Actions:", actions.shape)
print("Rewards:", rewards.shape)
print("Next states:", next_states.shape)
print("Dones:", dones.shape)

print("\nReplay Buffer test: SUCCESS!")
