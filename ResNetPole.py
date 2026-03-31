import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, CategoricalMixin, Model
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed
from torchvision import transforms as T
from torchvision.models import resnet18

TIMESTEPS = 500000
LEARNING_RATE = 0.001

env = gym.make("CartPole-v1", render_mode="rgb_array")
env.reset()
image = env.render()

# print(image.shape)
# plt.imshow(image)
# plt.show()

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

    def close(self):
        self.env.close()


set_seed()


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
env = wrap_env(env)

memory = RandomMemory(memory_size=1024, num_envs=env.num_envs, device=device)

models = {}
models["policy"] = Policy(env.observation_space, env.action_space, device)
models["value"] = Value(env.observation_space, env.action_space, device)

cfg = PPO_DEFAULT_CONFIG.copy()
cfg["rollouts"] = 1024
cfg["learning_epochs"] = 10
cfg["mini_batches"] = 32
cfg["discount_factor"] = 0.99
cfg["lambda"] = 0.95
cfg["learning_rate"] = LEARNING_RATE
cfg["learning_rate_scheduler"] = KLAdaptiveRL
cfg["learning_rate_scheduler_kwargs"] = {"kl_threshold": 0.008}
cfg["grad_norm_clip"] = 0.5
cfg["ratio_clip"] = 0.2
cfg["value_clip"] = 0.2
cfg["clip_predicted_values"] = False
cfg["entropy_loss_scale"] = 0.01
cfg["value_loss_scale"] = 0.5
cfg["mixed_precision"] = True
cfg["state_preprocessor"] = RunningStandardScaler
cfg["state_preprocessor_kwargs"] = {"size": env.observation_space, "device": device}
cfg["value_preprocessor"] = RunningStandardScaler
cfg["value_preprocessor_kwargs"] = {"size": 1, "device": device}
cfg["experiment"]["directory"] = "runs/torch/EncodedCartPole/ResNet"

if TIMESTEPS == 500000:
    timesteps_name = "500k"
elif TIMESTEPS == 1000000:
    timesteps_name = "1M"
elif TIMESTEPS == 2000000:
    timesteps_name = "2M"
else:
    timesteps_name = str(TIMESTEPS)
cfg["experiment"]["experiment_name"] = f"ResNet-LR{LEARNING_RATE}-{timesteps_name}"
print(cfg["experiment"]["experiment_name"])

agent = PPO(models=models, memory=memory, cfg=cfg,
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=device)

cfg_trainer = {"timesteps": TIMESTEPS, "headless": True}
trainer = SequentialTrainer(cfg=cfg_trainer, env=env, agents=[agent])
trainer.train()
