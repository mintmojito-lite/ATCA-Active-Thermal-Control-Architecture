import numpy as np
from rl_cooling_env import CoolingEnv
from stable_baselines3 import PPO

model = PPO.load("C:/ATCA/data/ppo_cooler_agent.zip")

data = np.load("C:/ATCA/data/air_voxels_temp.npy", allow_pickle=True).item()
temps_before = data["temps"]
coords = data["coords"]

env = CoolingEnv()
obs, _ = env.reset()

# Determine model's expected observation shape and provide compatible input
expected_shape = None
try:
	expected_shape = model.observation_space.shape
except Exception:
	expected_shape = None

exp_dim = expected_shape[0] if expected_shape and len(expected_shape) == 1 else None

# If the policy expects the full-field temperature vector, use that (resample/pad as needed).
if exp_dim is not None and exp_dim == temps_before.shape[0]:
	obs_for_policy = temps_before.astype(np.float32)
elif exp_dim is not None and exp_dim > 0:
	src = temps_before.astype(np.float32)
	src_len = src.shape[0]
	if src_len == exp_dim:
		obs_for_policy = src
	elif src_len > exp_dim:
		chunks = np.array_split(src, exp_dim)
		obs_for_policy = np.array([np.mean(c) if c.size>0 else 0.0 for c in chunks], dtype=np.float32)
	else:
		pad = np.full((exp_dim - src_len,), np.mean(src, dtype=np.float32), dtype=np.float32)
		obs_for_policy = np.concatenate([src, pad])
else:
	# fallback to the environment's summarized observation
	obs_for_policy = obs.astype(np.float32)

print(f"Model expects obs shape={expected_shape}, providing obs shape={obs_for_policy.shape}")

action, _ = model.predict(obs_for_policy, deterministic=True)

obs, reward, terminated, truncated, info = env.step(action)

temps_after = env.state.copy()
np.save("C:/ATCA/data/atca_after.npy", temps_after)

print("✔ ATCA output generated!")
print("Cooling action:", action[0])
print("Reward:", reward)
