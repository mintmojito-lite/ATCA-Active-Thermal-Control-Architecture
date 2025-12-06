from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from rl_cooling_env import CoolingEnv

env = DummyVecEnv([lambda: CoolingEnv()])

model = PPO("MlpPolicy", env, verbose=1)

model.learn(total_timesteps=30000)

model.save("C:/ATCA/data/ppo_cooler_agent.zip")

print("DONE: Model saved at C:/ATCA/data/ppo_cooler_agent.zip")
