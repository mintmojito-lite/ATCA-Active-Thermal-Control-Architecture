import gymnasium as gym
import numpy as np

data = np.load("C:/ATCA/data/air_voxels_temp.npy", allow_pickle=True).item()
coords = data["coords"]
initial_temp = data["temps"]

z_vals = coords[:, 2]
top_idx = np.where(z_vals > 20)[0]
bottom_idx = np.where(z_vals <= 4)[0]

cool_center = np.mean(coords[:, :2], axis=0)
cool_strength = 10.0

class CoolingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.action_space = gym.spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        # Observation: [top_mean, bottom_mean, max, std]
        self.observation_space = gym.spaces.Box(low=0, high=50, shape=(4,), dtype=np.float32)
        self.state = initial_temp.copy()

    def apply_cooling(self, intensity):
        d = np.linalg.norm(coords[:, :2] - cool_center, axis=1)
        cooling = np.exp(-d / 20) * (-intensity * cool_strength)
        self.state += cooling

    def get_obs(self):
        return np.array([
            np.mean(self.state[top_idx]),
            np.mean(self.state[bottom_idx]),
            np.max(self.state),
            np.std(self.state)
        ], dtype=np.float32)

    def get_reward(self):
        hot_voxels = np.where(self.state > 36)[0]  # target only hot air
        return -np.mean(self.state[hot_voxels]) if len(hot_voxels) > 0 else 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = initial_temp.copy()
        return self.get_obs(), {}

    def step(self, action):
        self.apply_cooling(float(action[0]))
        obs = self.get_obs()
        reward = self.get_reward()
        return obs, reward, False, False, {}
