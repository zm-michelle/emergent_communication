from typing import List

import torch
import torch.nn as nn
from torch.distributions import Categorical
 
from src.models.encoders import (
    ObsEncoder, obs_to_tensor,
)
from src.models.init import layer_init

POLICIES = ("reactive", "recurrent", "comm")


  
class NeighborStateEncoder(nn.Module):
    def __init__(
            self, 
            hidden=128, 
            method="mean",
            use_offsets=False, 
 
            ):
        super().__init__()
    
        self.out_dim = hidden

        self.method = method
        self.hidden = hidden

        if method == "attention":
            self.query_layer = layer_init(nn.Linear(hidden, hidden))
            self.key_layer = layer_init(nn.Linear(hidden, hidden))
 

        self.net = nn.Sequential(
            layer_init(nn.Linear(hidden + (2 if use_offsets else 0), hidden)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.ReLU(),
        )
        
        self.out_dim = hidden

    def forward(self, neighbors, offsets=None, own_encoding=None):

        present = (neighbors != 0).any(dim=-1, keepdim=True)
        messages = neighbors if offsets is None else torch.cat([neighbors, offsets], dim=-1)

        encoded = self.net(messages) * present

        if self.method == "mean":
            pooled = encoded.sum(dim=1) / present.sum(dim=1).clamp(min=1)
        elif self.method == "max":
            pooled = encoded.max(dim=1).values
        else:
            pooled = self.attend(encoded, present.squeeze(-1), own_encoding)

        return pooled
    
    def attend(self, encoded, present, own_encoding):
        #A Could be useful for more testing
        query = self.query_layer(own_encoding).unsqueeze(1)
        keys = self.key_layer(encoded)
        scores = (query * keys).sum(dim=-1) / self.hidden ** 0.5

        scores = scores.masked_fill(~present, float("-inf"))
        nobody_nearby = ~present.any(dim=1, keepdim=True)
        scores = scores.masked_fill(nobody_nearby, 0.0)

        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (weights * encoded).sum(dim=1)
    

class Actor(nn.Module):
    def __init__(
            self, view, 
            n_actions, hidden=128, 
            policy="recurrent", 
            pool_method="mean",
            options=None
        ):

        super().__init__()

        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
        
        options = options or {}
        self.policy = policy
        self.hidden = hidden

        self.encoder = ObsEncoder(view, hidden)
        backbone = self.encoder.out_dim

        if policy == "comm":
            self.neighbor_encoder = NeighborStateEncoder(
                hidden, 
                pool_method,
                use_offsets=options.get("message_positions", False),
            )
            backbone += self.neighbor_encoder.out_dim

        if policy == "reactive":
            self.core = nn.Sequential(layer_init(nn.Linear(backbone, hidden)), nn.ReLU())
        else:
            self.core = nn.GRUCell(backbone, hidden)

            for name, param in self.core.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(param) # as per MAPPO paper
                else:
                    nn.init.zeros_(param) 
        
        self.policy_head = layer_init(nn.Linear(hidden, n_actions), gain=0.01)
        self.n_actions = n_actions
        
    @property
    def device(self):
        return self.policy_head.weight.device
    
    def initial_state(self, batch_size):
        return torch.zeros(batch_size, self.hidden, device=self.device)

    def encode(self, obs):
        return self.encoder(obs_to_tensor(obs, device=self.device))

    def with_messages(self, encoded, neighbors, offsets=None):
        pooled = self.neighbor_encoder(neighbors, offsets, encoded)
        return torch.cat([encoded, pooled], dim=-1)
    
    def features(self, obs):

        encoded = self.encode(obs)

        if self.policy != "comm":
            return encoded, encoded

        neighbors = torch.as_tensor(obs["neighbors"], device=self.device).float()
        neighbor_offsets = None # [row, col] for each neighbor

        if "neighbor_offsets" in obs:
            neighbor_offsets = torch.as_tensor(obs["neighbor_offsets"], device=self.device).float()

        return self.with_messages(encoded, neighbors, neighbor_offsets), encoded

    def backbone_step(self, x, h):
        return self.core(x) if self.policy == "reactive" else self.core(x, h)
    
    def forward(self, obs, h):

        x, encoded = self.features(obs)
        new_h = self.backbone_step(x, h)

        return self.policy_head(new_h), new_h, encoded
  
    @torch.no_grad()
    def act(self, obs, h, deterministic=False):

        logits, new_h, encoded = self(obs, h)
        dist = Categorical(logits=logits)
        actions = dist.probs.argmax(-1) if deterministic else dist.sample()
        
        return actions, dist.log_prob(actions), new_h, encoded
    
    def evaluate_sequence(self, obs, actions, h0, reset_flags, return_hidden=False):
        "No gradient to message"
        num_chunks, length = actions.shape
        flat = {k: v.reshape((num_chunks * length,) + v.shape[2:]) for k, v in obs.items()}
        x, _ = self.features(flat)
        x = x.view(num_chunks, length, -1)

        h, steps = h0, []

        for t in range(length):
            h = h * (1.0 - reset_flags[:, t]).unsqueeze(-1)
            h = self.backbone_step(x[:, t], h)
            steps.append(h)

        hidden = torch.stack(steps, dim=1)
        dist = Categorical(logits=self.policy_head(hidden))

        if return_hidden:
            return dist.log_prob(actions), dist.entropy(), hidden
        
        return dist.log_prob(actions), dist.entropy()
    
    def evaluate_team_sequence(self, obs, actions, h0, reset_flags, detach_messages=False):
        raise NotImplementedError("Comm grad mode has not been implemented")
        