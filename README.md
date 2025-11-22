 Prerequisites & Installation
You will need Python installed (preferably 3.8+ and <3.14).
Install the required libraries using pip:
pip install gymnasium panda_gym stable-baselines3 shimmy

AI for Robotic Arm – Reinforcement Learning Using PPO
Team Members: 
Kahaan Gandhi (U23CS012)
Prem Jaiswar (U23CS102)
Krishna Agrawal (U23CS097)

📌 Project Overview
This project implements a Reinforcement Learning (RL) based control system for a 7-DOF Franka Emika Panda robotic arm using the PandaReach-v3 simulation environment.
The robotic arm learns to reach target locations autonomously using Proximal Policy Optimization (PPO) from the Stable-Baselines3 library.
The system is trained entirely in simulation using physics-based interactions and then tested in a rendered environment.

🎯 Problem Statement
Create a virtual platform where a simulated Panda robotic arm:
Learns to reach target positions,
Optimizes joint control policy using PPO,
Uses normalized observations and rewards,
Performs motion planning efficiently and reliably.

🧩 Assumptions
PandaReach-v3 realistically models robot physics and 7-DOF kinematics.
Normalization (VecNormalize) is consistent across training/testing.
PPO is well-suited for continuous control tasks.
Hardware supports training and rendering.
All target points lie within the robot’s workspace.

🧠 AI Modules Used
Reinforcement Learning (RL)
Proximal Policy Optimization (PPO)
Neural Network Policy Model
VecNormalize (State & Reward Normalization)
Vectorized Environment Wrapper (make_vec_env)
PandaReach-v3 Simulation Environment

📚 Research Papers
PPO Algorithm: Schulman et al., 2017
Stable-Baselines3: Raffin et al., 2021

🚀 Applications
Robotic manipulation tasks
Autonomous pick-and-place
AI-based motion planning
Sim-to-real transfer
Robotics research & prototyping

🔧 Important Components
PandaReach-v3 – Simulated 7-DOF robotic arm
Stable-Baselines3 PPO – Core RL algorithm
MultiInput Neural Network Policy – Handles dictionary observations
VecNormalize – Ensures stable learning

🛠️ Implementation Steps
1. Environment Setup
Install Gymnasium, Panda-Gym, Stable-Baselines3, PyBullet, etc.
Configure PandaReach-v3 simulation.

2. Training Environment
Initialize vectorized environment using make_vec_env().
Apply state & reward normalization with VecNormalize.

4. PPO Model Setup
Use MultiInputPolicy.
Enable TensorBoard logging for monitoring.

4. Training the Agent
Train PPO for 100,000+ timesteps.
Robot learns optimal joint movement via trial-and-error.

5. Saving the Model
Save policy model: PPO_100000.zip
Save normalization stats: vec_normalize_100000.pkl

6. Testing the Agent
Create a rendering-enabled environment (render_mode="human").
Load model + normalization statistics.
Run deterministic actions for 1000 steps.

🤖 Why PPO?
Stable and sample-efficient
Ideal for continuous control
Works well for high-dimensional actions (7-DOF robot)
Industry-standard for robotic learning

⚠️ Challenges & Learnings
Handling complex multi-input observation space
Ensuring VecNormalize consistency
Managing unstable early training behavior
Achieving convergence for precise robotic control
Synchronizing training, saving, and loading
Reducing jerky or random joint movements initially

📘 Course Modules Used
Module 1: Introduction to Robotics
Module 3: Robot Anatomy & Kinematics
Module 4: Mobile Robots – Sensing & Perception

This project demonstrates the integration of RL, simulation, and control theory to train a fully autonomous robotic arm.
This project demonstrates the integration of RL, simulation, and control theory to train a fully autonomous robotic arm.
