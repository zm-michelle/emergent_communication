# Adapted from https://github.com/zoeyuchao/mappo/blob/main/onpolicy/algorithms/r_mappo/r_mappo.py
import numpy as np
import torch
import torch.nn as nn
from src.agents.base import LearningAgent
from src.agents.value_norm import ValueNorm
from src.models.actor import Actor
from src.models.critic import Critic


def compute_gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    
    timesteps, num_envs, n_agents = rewards.shape

    is_terminated = terminated[:, :, None].astype(np.float32)
    done = (terminated | truncated)[:, :, None].astype(np.float32)
    advantages = np.zeros_like(rewards)

    running = np.zeros((num_envs, n_agents), dtype=np.float32)

    # Computed backwards from rollout
    for t in reversed(range(timesteps)):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - is_terminated[t]) - values[t]
        running = delta + gamma * lam * (1.0 - done[t]) * running
        advantages[t] = running

    return advantages, advantages + values


class MAPPO(LearningAgent):
    def __init__(
            self, cfg, observation_space, action_space, state_space
    ):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.n_agents = cfg.n_agents
        
        self.actor = Actor(
            cfg.view, action_space.n, cfg.hidden, cfg.policy, cfg.pool_method
        ).to(self.device)
        
        self.critic = Critic(
            state_shape=state_space.shape, n_agents=cfg.n_agents, state_mode=cfg.state_mode, hidden=cfg.hidden,
        ).to(self.device)
        
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr, eps=1e-5)
        self.value_norm = ValueNorm() if cfg.value_norm else None # Implemented as PopArt in code it was adapted from
        self.scale_state = state_space.dtype == np.uint8 # necessary for compatibility prev version 
        self.rnn_state = None
        

    def state_tensor(self, state):

        x = torch.as_tensor(state, device=self.device).float()
        return x / 255.0 if self.scale_state else x

    def denormalize(self, values):
        return self.value_norm.denormalize(values) if self.value_norm else values

    @torch.no_grad()
    def _values(self, state):
        """
        Helper fun: Normalization on critic outputs 
        - Refer to PopArt in van Hasselt et al. (2016)  
        """
        return self.denormalize(self.critic(self.state_tensor(state)).cpu().numpy())

    def act(self, observations: dict):

        names = list(observations)
        batch = {k: np.stack([observations[a][k] for a in names]) for k in observations[names[0]]}

        if self.rnn_state is None or self.rnn_state.shape[0] != len(names):
            self.rnn_state = self.actor.initial_state(len(names))
        
        actions, _, self.rnn_state, _ = self.actor.act(batch, self.rnn_state)

        return dict(zip(names, actions.cpu().numpy().tolist()))
    
    def reset(self):
        self.rnn_state = None

    def act_batch(self, obs, state):

        num_envs, n_agents = obs["terrain"].shape[:2]
         
        flat = {k: v.reshape((num_envs * n_agents,) + v.shape[2:]) for k, v in obs.items()}

        # In case first step of epsidoe
        if self.rnn_state is None or self.rnn_state.shape[0] != num_envs * n_agents:
            self.rnn_state = self.actor.initial_state(num_envs * n_agents)

        h_before = self.rnn_state.cpu().numpy().reshape(num_envs, n_agents, -1)

        gumbel = None
        
        actions, log_probs, self.rnn_state, _ = self.actor.act(flat, self.rnn_state, gumbel=gumbel)

        old_policy_outputs = {
            "log_probs": log_probs.cpu().numpy().reshape(num_envs, n_agents),
            "values": self._values(state),
            "rnn_state": h_before,
        }

        if self.cfg.policy == "comm":
            # Stored as data adding it to graph wastes memory
            with torch.no_grad():
                sent = self.actor.message(self.rnn_state)
                old_policy_outputs["hidden"] = sent.cpu().numpy().reshape(num_envs, n_agents, -1)
        
        return actions.cpu().numpy().reshape(num_envs, n_agents), old_policy_outputs
    
    def on_step_end(self, terminated, truncated):

        done = torch.as_tensor(terminated | truncated, device=self.device)
        # align done with corresponding robots to keep or delete memory for next episode
        keep = (~done).float().repeat_interleave(self.n_agents).unsqueeze(-1)

        self.rnn_state = self.rnn_state * keep


    def update(self, buffer):
       
        cfg = self.cfg
        timesteps, num_envs, n_agents = buffer.steps, buffer.num_envs, buffer.n_agents
        values = buffer.extras["values"]

        next_values = np.zeros_like(values)
        next_values[:-1] = values[1:]
        next_values[-1] = self._values(buffer.last_state)

        for (t, env_i), final_state in buffer.final_states.items():
            next_values[t, env_i] = self._values(final_state[None])[0]

        advantages, returns = compute_gae(
            buffer.rewards, values, next_values, buffer.terminated, buffer.truncated,
            cfg.gamma, cfg.gae_lambda,
        )

        # metric to determine the spread of returns critic captures
        ev = explained_variance(values, returns)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        if self.value_norm:
            self.value_norm.update(returns)
            target = self.value_norm.normalize(returns)
            old_values = self.value_norm.normalize(values)
        else:
            target, old_values = returns, values

        resets = np.zeros((timesteps, num_envs), dtype=np.float32)
        resets[1:] = (buffer.terminated | buffer.truncated)[:-1]

        actor_stats = self.update_actor(buffer, advantages, resets)
        critic_stats = self.update_critic(buffer, target, old_values)

        return {**actor_stats, **critic_stats, "explained_variance": ev}
    
    def update_actor(self, buffer, advantages, resets):

        cfg= self.cfg
        timesteps, num_envs, n_agents = buffer.steps, buffer.num_envs, buffer.n_agents
        
        # Since reactive doesnt use RNN
        L = cfg.chunk_length if self.actor.policy != "reactive" else 1 

        starts = np.arange(0, timesteps - L + 1,  L)
        offsets = np.arange(L)
        totals = {"policy_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        n_batches = 0


        chunks = np.array([( t, e, a ) for t in starts for e in range(num_envs) for a in range(n_agents)])

        views = None

        for _ in range(cfg.epochs):
            np.random.shuffle(chunks)
            for mb in np.array_split(chunks, cfg.num_minibatches):
                t_i = mb[:, 0 , None] + offsets
                env_i = mb[:, 1, None]

                # Only transfer necessary data to GPU
                to_device = lambda x, dtype=None: torch.as_tensor(x, device=self.device, dtype= dtype)

                actor_i = mb[:,2, None]
                buf_index = (t_i, env_i, actor_i)
                log_probs, entropy, hidden = self.actor.evaluate_sequence(
                    {k: to_device(v[buf_index]) for k, v in buffer.obs.items()},
                    to_device(buffer.actions[buf_index]),
                    to_device(buffer.extras["rnn_state"][mb[:, 0], mb[:, 1], mb[:, 2]] ),
                    to_device(resets[t_i, env_i]),
                    return_hidden=True
                )

                old = to_device(buffer.extras["log_probs"][buf_index])
                adv = to_device(advantages[buf_index])

                ratio = torch.exp(log_probs - old)
                clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)
                policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
                loss = policy_loss - cfg.entropy_coef * entropy.mean()

                self.actor_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                self.actor_opt.step()

                with torch.no_grad():
                    totals["policy_loss"] += policy_loss.item()
                    totals["entropy"] += entropy.mean().item()
                    totals["approx_kl"] += (old - log_probs).mean().item()
                    totals["clip_frac"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
                
                n_batches += 1 
            
        return {k: v / n_batches for k, v in totals.items()}
        
    def encode_buffer(self, buffer, batch=4096):

        timesteps, num_envs, n_agents = buffer.steps, buffer.num_envs, buffer.n_agents
        flat = {k: v.reshape((timesteps * num_envs * n_agents,) + v.shape[3:]) for k, v in buffer.obs.items()}
        encoded = torch.cat([self.actor.encode({k: v[i:i + batch] for k, v in flat.items()})
                             for i in range(0, timesteps * num_envs * n_agents, batch)])
        std = encoded.std(dim=0)
        standardized = (encoded - encoded.mean(dim=0)) / std.clamp(min=1e-6)
        standardized[:, std < 1e-6] = 0.0
        
        return standardized.view(timesteps, num_envs, n_agents, -1)
    
    def update_critic(self, buffer, target, old_values):

        cfg = self.cfg
        timesteps, num_envs = buffer.steps, buffer.num_envs
        indices = np.array([(t_i, e_i) for t_i in range(timesteps) for e_i in range(num_envs)])
        total, n_batches = 0.0, 0

        for _ in range(cfg.epochs):
            
            # To svoid correlated data -- MAPPO and PPO standard
            np.random.shuffle(indices)
            
            for mb in np.array_split(indices, cfg.num_minibatches):

                t_i, env_i = mb[:, 0], mb[:, 1]
                pred = self.critic(self.state_tensor(buffer.state[t_i, env_i]))

                target_t = torch.as_tensor( target[t_i, env_i], device=self.device, dtype=torch.float32)
                old_pred_t =  torch.as_tensor(old_values[t_i, env_i], device=self.device, dtype=torch.float32)

                clipped = old_pred_t + torch.clamp(pred - old_pred_t, -cfg.value_clip, cfg.value_clip)
                loss = torch.max((pred - target_t) ** 2, (clipped - target_t) **2).mean()

                self.critic_opt.zero_grad()
                (cfg.value_coef * loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.critic_opt.step()

                total += loss.item()
                n_batches += 1

        return {"value_loss": total / n_batches}
    
    def save(self, path):
        
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "value_norm": self.value_norm.state_dict() if self.value_norm else None,
        }, path)

    def load_weights(self, path, actor_only=False):
        
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"])
        
        if actor_only:
            return
        
        self.critic.load_state_dict(checkpoint["critic"])
        
        if self.value_norm:
            self.value_norm.load_state_dict(checkpoint["value_norm"])

    def load(self, path):

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_opt.load_state_dict(checkpoint["actor_opt"])
        self.critic_opt.load_state_dict(checkpoint["critic_opt"])
        
        if self.value_norm:
            self.value_norm.load_state_dict(checkpoint["value_norm"])
    
def explained_variance(pred, target):

        var = np.var(target)
        return float("nan") if var == 0 else float(1 - np.var(target - pred) / var)
    

def load_actor(checkpoint, cfg, n_actions, device="cpu"):

    actor = Actor(
        cfg.view, n_actions, cfg.hidden, cfg.policy, cfg.pool_method
    ).to(device)

    actor.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["actor"])
    
    return actor.eval()
