import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import torch
from skrl.agents.torch.dqn import DQN, DQN_DEFAULT_CONFIG
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed
from skrl.utils.model_instantiators.torch import Shape, deterministic_model

TIMESTEPS = 2000000
LEARNING_RATE = 0.0001

env = gym.make("CartPole-v1")
env = wrap_env(env)
set_seed() # for fixed reproducibility if needed

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

memory = RandomMemory(memory_size=50000, num_envs=env.num_envs, device=device, replacement=False)

models = {}
models["q_network"] = deterministic_model(observation_space=env.observation_space,
                                          action_space=env.action_space,
                                          device=device,
                                          clip_actions=False,
                                          network=[{
                                              "name": "net",
                                              "input": "STATES",
                                              "layers": [64, 64],
                                              "activations": "relu",
                                          }],
                                          output="ACTIONS")
models["target_q_network"] = deterministic_model(observation_space=env.observation_space,
                                                 action_space=env.action_space,
                                                 device=device,
                                                 clip_actions=False,
                                                 network=[{
                                                     "name": "net",
                                                     "input": "STATES",
                                                     "layers": [64, 64],
                                                     "activations": "relu",
                                                 }],
                                                 output="ACTIONS")

# initialize models' lazy modules
for role, model in models.items():
    model.init_state_dict(role)

# initialize models' parameters (weights and biases)
for model in models.values():
    model.init_parameters(method_name="normal_", mean=0.0, std=0.1)


# configure and instantiate the agent using the configurations from the docs
cfg = DQN_DEFAULT_CONFIG.copy()
cfg["batch_size"] = 64 # default is 64, 128 is for faster computation
cfg["mixed_precision"] = False # will try to use FP16 (half precision) when possible --> faster computations
cfg["target_network_frequency"] = 100 # update the target network every 100 steps
cfg["learning_starts"] = 100
cfg["exploration"]["final_epsilon"] = 0.04
cfg["exploration"]["timesteps"] = 5000
cfg["learning_rate"] = LEARNING_RATE
# logging to TensorBoard and write checkpoints (in timesteps)
cfg["experiment"]["write_interval"] = 5000
cfg["experiment"]["checkpoint_interval"] = 100000
cfg["experiment"]["directory"] = "runs/torch/CartPole/DQN"

if TIMESTEPS == 500000:
    timesteps_name = "500k"
elif TIMESTEPS == 1000000:
    timesteps_name = "1M"
elif TIMESTEPS == 2000000:
    timesteps_name = "2M"
else:
    timesteps_name = str(TIMESTEPS)
cfg["experiment"]["experiment_name"] = f"DQN-LR{LEARNING_RATE}-{timesteps_name}"
print(cfg["experiment"]["experiment_name"])

agent = DQN(models=models,
            memory=memory,
            cfg=cfg,
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=device)


# configure and instantiate the RL trainer
cfg_trainer = {"timesteps": TIMESTEPS, "headless": True}
trainer = SequentialTrainer(cfg=cfg_trainer, env=env, agents=[agent])
trainer.train()