import os

import cv2
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from skrl.agents.torch.ppo import PPO
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, CategoricalMixin, Model
from torchvision import transforms as T
from torchvision.models import resnet18
from tqdm import tqdm

env = gym.make("CartPole-v1", render_mode="rgb_array")
env.reset()
image = env.render()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

encoder = resnet18(pretrained=True)
encoder = torch.nn.Sequential(*list(encoder.children())[:-1])
encoder = encoder.to(device)
encoder.eval()

transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
])


def extract_features(img):
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        features = encoder(img_tensor)
    return features.view(-1).cpu().numpy()


class EncodedCartPole(gym.Env):
    def __init__(self, render_mode="rgb_array"):
        self.env = gym.make("CartPole-v1", render_mode=render_mode)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(512,), dtype=np.float32)
        self.action_space = self.env.action_space

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        frame = self.env.render()
        features = extract_features(frame)
        return features, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        frame = self.env.render()
        features = extract_features(frame)
        return features, reward, terminated, truncated, info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


class Policy(CategoricalMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)
        CategoricalMixin.__init__(self)

        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, self.num_actions)
        )

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}


class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self)

        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}


env = EncodedCartPole()
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# if you want to run this you NEED a gpu, takes way too long on cpu


memory = RandomMemory(memory_size=1024, device=device)

models = {}
models["policy"] = Policy(env.observation_space, env.action_space, device)
models["value"] = Value(env.observation_space, env.action_space, device)

agent = PPO(models=models, memory=memory, cfg={},
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=device)

# just need to swap this line to use this script with DINO and adjust the video_path
agent.load("runs/torch/EncodedCartPole/ResNet/ResNet-LR0.001-500k/checkpoints/best_agent.pt")

# Video setup
os.makedirs("videos", exist_ok=True)
video_path = "videos/ResNet-LR0.001-500k.mp4"
fps = 30
frames = []

# Simulation parameters
total_timesteps = 0
max_timesteps = 500000
record_interval = 20000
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
