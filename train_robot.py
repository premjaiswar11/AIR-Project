import gymnasium as gym
import panda_gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
import os

# 1. Create directories
models_dir = "models/PPO"
log_dir = "logs"
os.makedirs(models_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

# 2. Create the Environment
# We use make_vec_env to correctly wrap the environment for training
env = make_vec_env("PandaReach-v3", n_envs=1)

# 3. Normalize Data (Crucial for PPO)
# This helps the neural network by keeping all numbers roughly between -1 and 1
env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)

# 4. Initialize the Agent
# FIX: Changed "MlpPolicy" to "MultiInputPolicy" to handle the Dict observation space
model = PPO("MultiInputPolicy", env, verbose=1, tensorboard_log=log_dir)

# 5. Train Loop
TIMESTEPS = 10000
iters = 0

print("Training started...")
while True:
    iters += 1
    model.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False)
    
    # Save Model
    model.save(f"{models_dir}/PPO_{TIMESTEPS * iters}")
    
    # Save Normalization Stats (Required to run the test script later)
    env.save(f"{models_dir}/vec_normalize_{TIMESTEPS * iters}.pkl")
    
    if iters * TIMESTEPS >= 100000:
        break

print("Training Complete!")
env.close()