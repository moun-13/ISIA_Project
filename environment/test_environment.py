
import numpy as np

from environment.signature_inspection_env import (
    SignatureInspectionEnv
)


# Create one artificial episode for testing
episode = {
    "distances": np.array([
        0.10, 0.12, 0.15, 0.20,
        0.08, 0.11, 0.14, 0.18,
        0.09, 0.13, 0.16, 0.19,
        0.21, 0.17, 0.12, 0.10
    ], dtype=np.float32),

    "valid_regions": np.ones(16, dtype=bool),

    # 1 = genuine
    "label": 1
}


# Initialize environment
env = SignatureInspectionEnv(
    episodes=[episode],
    min_inspections=3
)

# Reset
observation, info = env.reset(seed=42)

print("========== ENVIRONMENT TEST ==========")

print("Observation shape:", observation.shape)
print("Action space:", env.action_space)
print("Initial information:", info)

assert observation.shape == (48,)

# Inspect three regions
for action in [0, 1, 2]:

    observation, reward, terminated, truncated, info = (
        env.step(action)
    )

    print(
        f"\nAction: {action}"
        f"\nReward: {reward}"
        f"\nTerminated: {terminated}"
        f"\nInspected regions: {info['inspected_regions']}"
    )

# Final decision: genuine
observation, reward, terminated, truncated, info = (
    env.step(16)
)

print("\n========== FINAL DECISION ==========")

print("Action: 16 (Genuine)")
print("Reward:", reward)
print("Terminated:", terminated)
print("Correct:", info["correct"])

assert terminated is True
assert reward == 1.0
assert info["correct"] is True

print("\nSUCCESS: Gymnasium environment works!")
