import numpy as np


class RolloutBuffer:
    def __init__(self, steps, num_envs, n_agents, observation_space, state_space):
        self.steps = steps
        self.num_envs = num_envs
        self.n_agents = n_agents

        per_agent_shape = (steps, num_envs, n_agents)
        per_env_shape = (steps, num_envs)

        self.obs = {
            name: np.zeros(per_agent_shape + space.shape, dtype=space.dtype)
            for name, space in observation_space.spaces.items()
        }

        self.state = np.zeros(per_env_shape + state_space.shape, dtype=state_space.dtype)
        self.actions = np.zeros(per_agent_shape, dtype=np.int64)
        self.rewards = np.zeros(per_agent_shape, dtype=np.float32)
        self.terminated = np.zeros(per_env_shape, dtype=bool)
        self.truncated = np.zeros(per_env_shape, dtype=bool)

        self.old_policy_outputs = {}
        self.final_states = {}
        self.last_state = None
        self.episodes = []
        self.next_step = 0

    def add(self, obs, state, actions, rewards, terminated, truncated, infos, **old_policy_outputs):
        "Store vector step"

        step = self.next_step

        if self.full:
            raise IndexError("buffer is full; call reset() or make a new one")

        for name in self.obs:
            self.obs[name][step] = obs[name]

        self.state[step] = state
        self.actions[step] = actions
        self.rewards[step] = rewards
        self.terminated[step] = terminated
        self.truncated[step] = truncated

        self.store_old_policy_outputs(step, old_policy_outputs)
        self.record_finished_episodes(step, terminated, truncated, infos)
        self.next_step += 1

    def store_old_policy_outputs(self, step, old_policy_outputs):

        for name, value in old_policy_outputs.items():
            if name not in self.old_policy_outputs:
                self.old_policy_outputs[name] = np.zeros((self.steps,) + np.shape(value), dtype=np.float32)
            
            self.old_policy_outputs[name][step] = value

    def record_finished_episodes(self, step, terminated, truncated, infos):
        
        for env_index, info in enumerate(infos):
            if "episode" not in info:
                continue
            
            self.episodes.append(info["episode"])

            cut_off_by_time_limit = truncated[env_index] and not terminated[env_index]
            
            if cut_off_by_time_limit:
                self.final_states[(step, env_index)] = info["final_state"]

    def reset(self):
        "Empty the buffer for the next rollout"

        self.next_step = 0
        self.final_states = {}
        self.last_state = None
        self.episodes = []

    def finish(self, last_state):
        self.last_state = last_state

    @property
    def full(self):
        return self.next_step == self.steps
