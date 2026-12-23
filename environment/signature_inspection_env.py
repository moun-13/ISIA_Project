
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from environment.reward_function import inspection_reward


class SignatureInspectionEnv(gym.Env):
    """
    Gymnasium environment for intelligent signature inspection.

    Actions:
        0-15 : Inspect one signature region.
        16   : Accept signature as genuine.
        17   : Reject signature as forged.

    Observation:
        16 normalized distances (visible after inspection)
        16 inspected-region indicators
        16 valid-region indicators
    """

    def __init__(
        self,
        episodes,
        min_inspections=3,
        inspect_cost=0.02
    ):
        super().__init__()

        self.episodes = episodes
        self.min_inspections = min_inspections
        self.inspect_cost = inspect_cost

        if not episodes:
            raise ValueError("Episodes cannot be empty.")

        # 16 region actions + 2 final decisions
        self.action_space = spaces.Discrete(18)

        # 16 distances + 16 visited flags + 16 valid flags
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(48,),
            dtype=np.float32
        )

        self.current_episode = None
        self.distances = None
        self.valid_regions = None
        self.visited = None
        self.label = None
        self.terminated = False

    def _get_observation(self):

        # Hidden distances remain zero until inspection.
        visible_distances = np.zeros(16, dtype=np.float32)

        visible_distances[self.visited] = (
            self.distances[self.visited] / 2.0
        )

        observation = np.concatenate([
            visible_distances,
            self.visited.astype(np.float32),
            self.valid_regions.astype(np.float32)
        ])

        return observation.astype(np.float32)

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        if options and "episode_index" in options:
            index = int(options["episode_index"])

            if not 0 <= index < len(self.episodes):
                raise ValueError("Invalid episode index.")
        else:
            index = int(
                self.np_random.integers(len(self.episodes))
            )

        self.current_episode = self.episodes[index]

        self.distances = np.asarray(
            self.current_episode["distances"],
            dtype=np.float32
        )

        self.valid_regions = np.asarray(
            self.current_episode["valid_regions"],
            dtype=bool
        )

        self.label = int(self.current_episode["label"])

        if self.distances.shape != (16,):
            raise ValueError("Distances must contain 16 values.")

        if self.valid_regions.shape != (16,):
            raise ValueError("Valid regions must contain 16 values.")

        if self.label not in (0, 1):
            raise ValueError("Label must be 0 or 1.")

        if not self.valid_regions.any():
            raise ValueError("Episode has no informative regions.")

        if not np.isfinite(self.distances).all():
            raise ValueError("Distances must be finite.")

        if (self.distances < 0).any() or (self.distances > 2).any():
            raise ValueError("Distances must be between 0 and 2.")

        self.visited = np.zeros(16, dtype=bool)
        self.terminated = False

        observation = self._get_observation()

        info = {
            "episode_index": index,
            "valid_regions": int(self.valid_regions.sum())
        }

        return observation, info

    def step(self, action):

        if self.current_episode is None:
            raise RuntimeError("Call reset() before step().")

        if self.terminated:
            raise RuntimeError("Episode terminated. Call reset().")

        action = int(action)

        reward = 0.0
        terminated = False
        prediction = None

        # Actions 0-15: inspect a region
        if 0 <= action < 16:

            already_visited = bool(self.visited[action])
            unavailable = not bool(self.valid_regions[action])

            reward = inspection_reward(
                action_type="inspect",
                already_inspected=already_visited,
                unavailable=unavailable,
                inspect_cost=self.inspect_cost
            )

            if not already_visited and not unavailable:
                self.visited[action] = True

        # Action 16: predict genuine
        elif action == 16:

            prediction = 1

            required = min(
                self.min_inspections,
                int(self.valid_regions.sum())
            )

            correct = prediction == self.label

            reward = inspection_reward(
                action_type="decision",
                correct=correct,
                inspections=int(self.visited.sum()),
                min_inspections=required
            )

            terminated = True

        # Action 17: predict forged
        elif action == 17:

            prediction = 0

            required = min(
                self.min_inspections,
                int(self.valid_regions.sum())
            )

            correct = prediction == self.label

            reward = inspection_reward(
                action_type="decision",
                correct=correct,
                inspections=int(self.visited.sum()),
                min_inspections=required
            )

            terminated = True

        else:
            raise ValueError("Invalid action.")

        self.terminated = terminated

        observation = self._get_observation()

        info = {
            "label": self.label,
            "prediction": prediction,
            "inspected_regions": int(self.visited.sum()),
            "correct": (
                prediction == self.label
                if prediction is not None
                else None
            )
        }

        return observation, float(reward), terminated, False, info
