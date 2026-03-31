import gymnasium as gym
import torch
import os
import cv2
import numpy as np
from tqdm import tqdm
import torch.nn as nn

from skrl.agents.torch.ppo import PPO
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, Model, CategoricalMixin
from skrl.utils import set_seed

# Set seed for reproducibility
set_seed(42)

# Define policy and value networks
class Policy(CategoricalMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)
        CategoricalMixin.__init__(self)
        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_actions)
        )

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}

class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self)
        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}

# Setup environment and device
env = gym.make("CartPole-v1", render_mode="rgb_array")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set up memory and models
memory = RandomMemory(memory_size=50000, device=device, replacement=False)

models = {
    "policy": Policy(env.observation_space, env.action_space, device),
    "value": Value(env.observation_space, env.action_space, device)
}

agent = PPO(models=models,
            memory=memory,
            cfg={},
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=device)

agent.load("runs/torch/CartPole/PPO/PPO-LR0.0001-500k/checkpoints/best_agent.pt")

# Video setup
os.makedirs("videos", exist_ok=True)
video_path = "videos/PPO-LR0.0001-500k.mp4"
fps = 30
frames = []

# Simulation parameters
total_timesteps = 0
max_timesteps = 500_000
record_interval = 20_000
next_record = 0
episode_num = 1

pbar = tqdm(total=max_timesteps, desc="Simulating PPO timesteps", unit="step")

while total_timesteps < max_timesteps:
    obs, _ = env.reset()
    state = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    done = False
    episode_frames = []
    timestep_in_episode = 0

    # Record this episode if we're past the next threshold
    record_this_episode = total_timesteps >= next_record

    while not done and total_timesteps < max_timesteps:
        with torch.no_grad():
            action, _, _ = agent.act(
                state,
                timestep=timestep_in_episode,
                timesteps=total_timesteps
            )

        obs, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated
        state = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)

        if record_this_episode:
            frame = env.render()
            # Add episode number in top-left corner
            cv2.putText(frame, f"Timestep {total_timesteps}", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            episode_frames.append(frame)

        timestep_in_episode += 1
        total_timesteps += 1
        pbar.update(1)

    if record_this_episode:
        frames.extend(episode_frames)
        episode_num += 1
        next_record += record_interval

env.close()
pbar.close()

# Write to video file
if frames:
    h, w, _ = frames[0].shape
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"Video saved to: {video_path}")
else:
    print("No frames recorded.")
