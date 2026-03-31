import os

import cv2
import gymnasium as gym
import torch
from skrl.agents.torch.dqn import DQN
from skrl.memories.torch import RandomMemory
from skrl.utils.model_instantiators.torch import deterministic_model
from tqdm import tqdm

# Setup environment and agent
env = gym.make("CartPole-v1", render_mode="rgb_array")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

memory = RandomMemory(memory_size=50000, device=device, replacement=False)

models = {
    "q_network": deterministic_model(
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
        network=[{
            "name": "net",
            "input": "STATES",
            "layers": [64, 64],
            "activations": "relu"
        }],
        output="ACTIONS"
    ),
    "target_q_network": deterministic_model(
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
        network=[{
            "name": "net",
            "input": "STATES",
            "layers": [64, 64],
            "activations": "relu"
        }],
        output="ACTIONS"
    )
}

agent = DQN(models=models, memory=memory, cfg={},
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=device)

agent.load("runs/torch/CartPole/DQN/DQN-LR0.0001-2M/checkpoints/best_agent.pt")

# Video output setup
video_path = "videos/DQN-LR0.0001-2M.mp4"
os.makedirs("videos", exist_ok=True)
fps = 30
frames = []

# Simulation parameters
total_timesteps = 0
max_timesteps = 2040001
record_interval = 40_000
next_record = 0
pbar = tqdm(total=max_timesteps, desc="Simulating", unit="step")

while total_timesteps < max_timesteps:
    obs, _ = env.reset()
    state = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    done = False
    timestep_in_episode = 0
    episode_frames = []

    # Record every N timesteps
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

            cv2.putText(frame, f"Timestep {total_timesteps}", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            episode_frames.append(frame)

        timestep_in_episode += 1
        total_timesteps += 1
        pbar.update(1)

    if record_this_episode:
        frames.extend(episode_frames)
        next_record += record_interval  # schedule next episode to record

env.close()
pbar.close()

# Save video using OpenCV
if frames:
    h, w, _ = frames[0].shape
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"Video saved to {video_path}")
