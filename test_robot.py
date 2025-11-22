import gymnasium as gym
import panda_gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
import time

# 1. Load the environment
# We use make_vec_env because VecNormalize requires it
# render_mode="human" creates the visualization window
env = make_vec_env("PandaReach-v3", n_envs=1, env_kwargs={"render_mode": "human"})

# 2. Load the "Translator" (Normalization Stats)
# This is critical so the robot sees the world correctly (normalized inputs)
stats_path = "models/PPO/vec_normalize_100000.pkl"
env = VecNormalize.load(stats_path, env)

# 3. Disable Training Mode
# We don't want to update the statistics while just watching the robot
env.training = False
env.norm_reward = False

# 4. Load the Brain
model_path = "models/PPO/PPO_100000.zip"
model = PPO.load(model_path, env=env)

print("Robot loaded. Starting simulation...")
print("Press Ctrl+C in the terminal to stop.")

# 5. Run Simulation
total_episodes = 0
failed_episodes = 0
obs = env.reset()

try:
    for i in range(1000):
        # The model predicts the best action based on the observation
        # deterministic=True makes the robot use its best move, not a random exploration move
        action, _states = model.predict(obs, deterministic=True)        
        # Step the environment
        obs, reward, done, info = env.step(action)
        # Slow down the loop to make it visible (approx 20 FPS)
        time.sleep(0.1)
        if done[0]:
            total_episodes += 1
            
            # Check if it was a success or failure
            # info is a list of dicts. We check the first one.
            is_success = info[0].get("is_success", False)
            
            if not is_success:
                failed_episodes += 1
                result_msg = "❌ FAILED (Timeout)"
            else:
                result_msg = "✅ SUCCESS"
            
            # Calculate Error Rate
            error_rate = (failed_episodes / total_episodes) * 100
            
            print(f"Episode {total_episodes}: {result_msg} | Error Rate: {error_rate:.2f}%")
        
except KeyboardInterrupt:
    print("\nSimulation stopped by user.")

env.close()