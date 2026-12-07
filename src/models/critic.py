import torch
import torch.nn as nn
from src.models.init import layer_init

class GridStateEncoder(nn.Module):
    def __init__(self, state_shape, hidden=128):
        super().__init__()
        n_channels = state_shape[0]
        self.conv = nn.Sequential(
            layer_init(nn.Conv2d(n_channels, 32, 3, padding=1)), 
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 3, stride=2, padding=1)), 
            nn.ReLU(), # H/2
            layer_init(nn.Conv2d(64, 64, 3, stride=2, padding=1)), 
            nn.ReLU(), # H/4
            nn.Flatten(),
        )

        with torch.no_grad(): # 
            n_flat = self.conv(torch.zeros(1, *state_shape)).shape[1]

        self.fc = nn.Sequential(layer_init(nn.Linear(n_flat, hidden)), nn.ReLU())
        self.out_dim = hidden

    def forward(self, x):
        return self.fc(self.conv(x))
    
class VectorStateEncoder(nn.Module):
    def __init__(self, state_shape, hidden=128):
        super().__init__()
        
        self.net = nn.Sequential(
            layer_init(nn.Linear(state_shape[0], hidden)), 
            nn.ReLU(),
            layer_init(nn.Linear(hidden, hidden)), 
            nn.ReLU(),
        )
        self.out_dim = hidden

    def forward(self, x):
        return self.net(x)
  
class Critic(nn.Module):
    def __init__(
            self, 
            state_shape, 
            n_agents, 
            state_mode, 
            hidden=128,
        
        ):
        super().__init__()

        if state_mode == "grid":
            self.encoder = GridStateEncoder(state_shape, hidden)
        elif state_mode == "vector":
            self.encoder = VectorStateEncoder(state_shape, hidden)
        else:
            raise ValueError(f"unknown state_mode {state_mode!r}")
        
        self.value_head = layer_init(nn.Linear(self.encoder.out_dim, n_agents), gain=1.0)

        
    def forward(self, state,):
        return self.value_head(self.encoder(state))