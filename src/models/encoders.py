import torch
import torch.nn as nn
import torch.nn.functional as F
 
from src.environment.env import OUTSIDE
from src.environment.tasks import TaskType
from src.environment.terrain import N_TERRAINS
from src.models.init import layer_init

TERRAIN_CLASSES = N_TERRAINS + 1 
TASK_CLASSES = len(TaskType) + 1
OBS_CHANNELS = TERRAIN_CLASSES + 1 + TASK_CLASSES

def obs_to_tensor(obs, device=None):

    terrain = torch.as_tensor(obs["terrain"], device=device).long() - OUTSIDE
    tasks = torch.as_tensor(obs["tasks"], device=device).long()
    robots = torch.as_tensor(obs["robots"], device=device).float()

    terrain = F.one_hot(terrain, TERRAIN_CLASSES)
    tasks = F.one_hot(tasks, TASK_CLASSES)

    x = torch.cat([terrain.float(), robots.unsqueeze(-1), tasks.float()], dim=-1)

    # change axis order for channels to come second to fit convolutions
    return x.permute(0,3,1,2) 

class ObsEncoder(nn.Module):
    def __init__(self, view, hidden=128, channels=32):
        super().__init__()

        self.net = nn.Sequential(
            layer_init(nn.Conv2d(OBS_CHANNELS, channels, 3, padding=1)),
            nn.ReLU(),
            layer_init(nn.Conv2d(channels, channels, 3, padding=1)),
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(channels * view * view, hidden)),
            nn.ReLU()
        )

        self.out_dim = hidden

    def forward(self, x):
        return self.net(x)