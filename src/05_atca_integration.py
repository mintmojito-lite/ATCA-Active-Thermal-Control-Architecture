import os
import numpy as np
import torch
from stable_baselines3 import PPO
from rl_cooling_env import CoolingEnv
import importlib.util

# Dynamic import for module with a numeric prefix filename
predictor_path = os.path.join(os.path.dirname(__file__), "04_airflow_predictor.py")
spec = importlib.util.spec_from_file_location("airflow_predictor", predictor_path)
airflow_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(airflow_mod)
PINN = getattr(airflow_mod, "PINN")

# Load voxel data (compatible with multiple saved formats)
data = np.load("C:/ATCA/data/air_voxels_temp.npy", allow_pickle=True).item()
if "coords" in data:
	coords = np.array(data["coords"])
else:
	coords = np.vstack((data.get("x", []), data.get("y", []), data.get("z", []))).T
temps = data.get("temp", data.get("temps"))

coords_t = torch.tensor(coords, dtype=torch.float32)

# Load PINN airflow model
wind = torch.tensor([1.0, 0.0, 0.2])  # Same wind used in training
pinn = PINN()
pinn.load_state_dict(torch.load("C:/ATCA/data/pinn_airflow.pt"))
pinn.eval()

# Load RL cooling model
model = PPO.load("C:/ATCA/data/ppo_cooler_agent.zip")

# Predict current heat map
pred_before = pinn(coords_t, wind).detach().numpy().flatten()

# RL action (cooling decision)
env = CoolingEnv()
# Determine what observation shape the loaded policy expects and provide it.
expected_shape = None
try:
	expected_shape = model.observation_space.shape
except Exception:
	expected_shape = None

# Prefer full-field observation if policy expects it, otherwise use env summary
if expected_shape is not None and len(expected_shape) == 1:
	exp_dim = expected_shape[0]
else:
	exp_dim = None

if exp_dim is not None and exp_dim == pred_before.shape[0]:
	obs_for_policy = pred_before.astype(np.float32)
elif exp_dim is not None and exp_dim == coords_t.shape[0]:
	# policy expects raw coords-length observation
	obs_for_policy = pred_before.astype(np.float32)
else:
	# If the policy expects a different-length full-field vector, try to resample
	if exp_dim is not None and exp_dim > 0:
		src = pred_before
		src_len = src.shape[0]
		if src_len == 0:
			raise ValueError("pred_before is empty, cannot build observation for policy")
		if src_len == exp_dim:
			obs_for_policy = src.astype(np.float32)
		elif src_len > exp_dim:
			# downsample by averaging into exp_dim bins
			chunks = np.array_split(src, exp_dim)
			obs_for_policy = np.array([np.mean(c) if c.size>0 else 0.0 for c in chunks], dtype=np.float32)
		else:
			# src shorter than expected: pad with the mean
			pad = np.full((exp_dim - src_len,), np.mean(src, dtype=np.float32), dtype=np.float32)
			obs_for_policy = np.concatenate([src.astype(np.float32), pad])
	else:
		# fallback to the env's summarized observation
		obs_tmp = env.reset()
		obs_for_policy = obs_tmp[0] if isinstance(obs_tmp, tuple) else obs_tmp

# Ensure obs_for_policy is a 1-D numpy array with expected dim if available
if exp_dim is not None:
	obs_for_policy = np.asarray(obs_for_policy, dtype=np.float32).reshape(exp_dim,)
else:
	obs_for_policy = np.asarray(obs_for_policy, dtype=np.float32)

print(f"Policy observation_space.shape={expected_shape}, provided obs shape={obs_for_policy.shape}")

action, _ = model.predict(obs_for_policy, deterministic=True)

# Apply cooling: update predicted temps (action may be array-like)
action_value = float(np.asarray(action).ravel()[0])
pred_after = pred_before - action_value * 1.5

# Save results for visualization
np.save("C:/ATCA/data/pred_before.npy", pred_before)
np.save("C:/ATCA/data/pred_after.npy", pred_after)

print("Integrated ATCA-AI prediction complete!")
