import functools
import matplotlib.pyplot as plt
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv
from collections import Counter

from src.environment.movement import ACTIONS, Direction, MovementMessage
from src.environment.render import render_frame
from src.environment.tasks import ActionType, TaskStatus, TaskType
from src.environment.terrain import N_TERRAINS
from src.environment.world import World
from src.environment.navigation_metrics import NavigationMetrics


N_MOVES = len(ACTIONS)
SPECIAL_ACTIONS = list(ActionType)
N_SPECIAL = len(SPECIAL_ACTIONS)
ACTION_NAMES = [d.name for d in ACTIONS] + [a.name for a in SPECIAL_ACTIONS]
 
OUTSIDE = -1

class RescueEnv(ParallelEnv):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 10, "name": "rescue_v0"}
    def __init__(
            self, 
            size, 
            view, 
            max_steps, 
            render_mode, 
            n_agents,
            seed=None,
            cell_px=12,
            reward_mode="shared",
            team_weight=0.5,  
            **world_kwargs
        ):
        
        if view % 2 == 0:
            raise ValueError("view must be odd so the agent sits in the center")
        
        self.reward_mode = reward_mode
        self.team_weight = team_weight
        self.size = size
        self.view = view # observable space
        self.max_steps = max_steps 
        self.n_agents = n_agents

        self.render_mode = render_mode
        self.cell_px = cell_px
         
        
        self.possible_agents = [f"agent_{i}" for i in range(n_agents)]
        self.agent_ids = {a: i for i, a in enumerate(self.possible_agents)} 


        self.agents = []
        self._seed_rng = np.random.default_rng(seed)
        self.world = World(size=size, n_robots=n_agents, map_seed=self._next_map_seed(), **world_kwargs)
        self.steps = 0
        self.last_specials = {}
        self._fig = None

        self._reset_stats()

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        v = self.view
        return spaces.Dict({
            "terrain": spaces.Box(OUTSIDE, N_TERRAINS - 1, (v, v), np.int8),
            "robots": spaces.Box(0, 1, (v, v), np.int8),
            "tasks": spaces.Box(0, len(TaskType), (v, v), np.int8)
        })

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return  spaces.Discrete(N_MOVES + N_SPECIAL)
    
    def _next_map_seed(self):
        return int(self._seed_rng.integers(2**63))
    
    def reset(self, seed=None, options=None):

        # ensure new map is generated per episode
        if seed is not None:
            self._seed_rng = np.random.default_rng(seed)

        map_seed = (options or {}).get("map_seed")

        if map_seed is None:
            map_seed = self._next_map_seed()
        
        self.world.reset(map_seed)
        self.agents = self.possible_agents[:]
        self.steps = 0
        self.last_specials = {}
        self._reset_stats()

        if seed is not None:
            for agent in self.possible_agents:
                self.action_space(agent).seed(seed + self.agent_ids[agent])

        observations = self._observe_all()
        infos = {a: {} for a in self.agents}

        return observations, infos
    
    def step(self, actions):

        moves, specials = {}, {}

        for agent, a in actions.items():
            robot_id = self.agent_ids[agent]
            a = int(a)

            # movement in map
            if a < N_MOVES:
                moves[robot_id] = ACTIONS[a]
                specials[robot_id] = None
            # task-related action
            else:
                moves[robot_id] = Direction.STAY
                specials[robot_id] = SPECIAL_ACTIONS[a - N_MOVES]

        # validates movement actions and updates robot grid positions
        positions_before = self.world.robot_positions.copy()
        
        messages = self.world.update_robot_coords(moves)
        
        self.navigation_metrics.update(
        positions_before,
        self.world.robot_positions,
        self.world.tasks,
        self.view
)
        
        
        # obtains reward for robot actions considering robot location
        team_reward, robot_rewards = self.world.age(specials)

        self.last_specials = specials
        self.steps += 1

        # undecided where and how to end episdes since infinite horizon
        truncated = self.steps >= self.max_steps
        rewards, infos = {}, {}

        for agent in self.agents:
            robot_id = self.agent_ids[agent]
            indiv = robot_rewards.get(robot_id, 0.0)
            rewards[agent] = self._combine_reward(team_reward, indiv)
            move_msg = messages.get(robot_id)
            a = int(actions.get(agent, ACTION_NAMES.index("STAY")))
            
            self._record(agent, a, move_msg, team_reward, indiv, rewards[agent])
            
            infos[agent] = {
                "action": ACTION_NAMES[a],
                "move": move_msg.name if move_msg is not None else None,
                "team_reward": team_reward,
                "individual_reward": indiv,
            }
        
        self._record_events(team_reward)
 
        terminations = {a: False for a in self.agents}
        truncations = {a: truncated for a in self.agents}

        if truncated:
            for agent in self.agents:
                infos[agent]["episode"] = self.agent_summary(agent)

        observations = self._observe_all()
 
        if self.render_mode == "human":
            self.render()

        if truncated:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def _combine_reward(self, team, indiv):

        if self.reward_mode == "shared":
            return team
        
        if self.reward_mode == "individual":
            return indiv
        
        return self.team_weight * team + (1 - self.team_weight) * indiv
 
    def _reset_stats(self):
        """
        Per-agent and per-episode tracking, cleared every reset.
        """
        
        self.navigation_metrics = NavigationMetrics(self.size)
        self.agent_stats = {
            agent: {
                "action_counts": Counter(), # dist of chosen actions   
                "history": [], # actions at each timestep               
                "blocked_moves": 0,  
                "individual_reward": 0.0,   
                "reward": 0.0,                 
            }
            for agent in self.possible_agents
        }

        self.episode_stats = {
            "team_reward": 0.0,
            "completed": Counter(),   
            "expired": Counter(),
        }
 
    def _record(self, agent, a, move_msg, team, indiv, given):

        s = self.agent_stats[agent]
        s["action_counts"][ACTION_NAMES[a]] += 1
        s["history"].append(a)

        # consider improving logging to also log other errors
        if move_msg is not None and move_msg is not MovementMessage.VALID:
            s["blocked_moves"] += 1

        s["individual_reward"] += indiv
        s["reward"] += given
 
    def _record_events(self, team_reward):

        self.episode_stats["team_reward"] += team_reward  # once per step, not per agent
        
        for _, task_type, status in self.world.last_events:
            key = "completed" if status is TaskStatus.COMPLETED else "expired"
            self.episode_stats[key][task_type.name] += 1
            
    def navigation_summary(self):
        return self.navigation_metrics.summary()
    def agent_summary(self, agent):
        s = self.agent_stats[agent]

        return {
            "action_counts": dict(s["action_counts"]),
            "blocked_moves": s["blocked_moves"],
            "individual_reward": s["individual_reward"],
            "reward": s["reward"],
            "steps": len(s["history"]),
        }
    
    def _observe_all(self):

        obs_radius = self.view // 2

        # padding necessary in case obs radius doesn't fit in map
        terrain = np.pad(self.world.terrain.astype(np.int8), obs_radius, constant_values=OUTSIDE)
        robots = np.pad(self.world.robot_grid.astype(np.int8), obs_radius)
        tasks = np.pad(self.world.task_map, obs_radius)
 
        obs = {}

        for agent in self.agents:

            # retrieve current robot's positions
            y, x = self.world.robot_positions[self.agent_ids[agent]]
            obs_window = (slice(y, y + self.view), slice(x, x + self.view))

            obs[agent] = {
                "terrain": terrain[obs_window].copy(),
                "robots": robots[obs_window].copy(),
                "tasks": tasks[obs_window].copy(),
            }

        return obs
    
    def render(self):

        frame = self._render_frame()

        # show sim on screen
        if self.render_mode == "human":
            # initialize frame
            if self._fig is None:
                plt.ion()
                self._fig, ax = plt.subplots(figsize=(8, 8))
                ax.axis("off")
                self._im = ax.imshow(frame)

            # update frame
            else:
                self._im.set_data(frame)

            self._fig.axes[0].set_title(
                f"step {self.steps}   tasks {len(self.world.tasks)}"
            )

            # control update speed
            plt.pause(1 / self.metadata["render_fps"])

            return None
        
        return frame
  
    def _render_frame(self):
        return render_frame(self.world, self.last_specials, self.cell_px)
    
    def close(self):

        if self._fig is not None:
             
            plt.close(self._fig)
            self._fig = None

