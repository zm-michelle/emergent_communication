import functools
import matplotlib.pyplot as plt
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv
from collections import Counter

from src.environment.movement import ACTIONS, Direction, MovementMessage
from src.environment.render import compose_frame, render_frame
from src.environment.tasks import ActionType, TaskStatus, TaskType
from src.environment.terrain import N_TERRAINS
from src.environment.world import World
from src.environment.navigation_metrics import NavigationMetrics


N_MOVES = len(ACTIONS)
SPECIAL_ACTIONS = list(ActionType)
N_SPECIAL = len(SPECIAL_ACTIONS)
ACTION_NAMES = [d.name for d in ACTIONS] + [a.name for a in SPECIAL_ACTIONS]
 
OUTSIDE = -1

STATE_MODES = ("grid", "vector")
REWARD_MODES = (
    "difference", # reward is progress each robot's own action added
    "task_progress", # progress of the task the robot stands on, whoever did the work
    "individual", # progress it added + completion bonus
    "shared",  # same reward for all robots: task progress + completion bonus + penalties
    "mixed"# team weight * shared + ( 1 - team_weight) * individual
)

GRID_CHANNELS = 1 + 1 + len(TaskType) + 3
TASK_FEATURES = 4 + len(TaskType) + 2
TERRAIN_CODES = np.arange(N_TERRAINS).reshape(N_TERRAINS, 1, 1)  
TASK_VALUES = np.array([t.value for t in TaskType])[:, None, None]
TASK_INDEX = {t: i for i, t in enumerate(TaskType)}
 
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
            state_mode='grid',
            hidden_dim=128,
            shaping_weight=0.0,
            find_bonus=0.0, # reward per step for standing on any task
            find_credit="team", # shared mode: "team" or "own" (only robots on a task get the bonus)
            state_shows_actions=False, # critic's state holds the robot actions

            # Note: These are for the actor state
            message_range=-1, # -1 = view
            observe_task_status=False, # visible task progress an time lfet
            observe_actions=False, # see task action
            observe_id=False, # Know which robot is which 
            #BE CAREFUL: if robots know each other in comm a few of the experiment's principles break
            observe_position=False, # know robot's position on map
            message_positions=False, # know where each
            message_ids=False,
            hide_task_types=False,  # robot can see what kind of task each task is
            **world_kwargs
        ):
        
        if view % 2 == 0:
            raise ValueError("view must be odd so the agent sits in the center")

        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
        
        if state_mode not in STATE_MODES:
            raise ValueError(f"state_mode must be one of {STATE_MODES}")
 

        if state_mode not in STATE_MODES:
            raise ValueError(f"state_mode must be one of {STATE_MODES}")
        
        self.state_mode = state_mode

        self.reward_mode = reward_mode
        self.team_weight = team_weight
        self.size = size
        self.view = view # observable space
        self.max_steps = max_steps 
        self.n_agents = n_agents

        self.neighbor_radius = view // 2 if message_range < 0 else message_range
        # message slots per robot: at most every other robot
        self.max_neighbors = max(1, n_agents - 1)
        self.observe_task_status = observe_task_status
        self.observe_actions = observe_actions
        self.observe_id = observe_id
        self.observe_position = observe_position
        self.message_positions = message_positions
        self.render_mode = render_mode
        self.cell_px = cell_px

        self.message_ids = message_ids
        self.hide_task_types = hide_task_types

        self.possible_agents = [f"agent_{i}" for i in range(n_agents)]
        self.agent_ids = {a: i for i, a in enumerate(self.possible_agents)}

        self.hidden_dim = hidden_dim
        self.shaping_weight = shaping_weight
        self.find_bonus = find_bonus
        self.find_credit = find_credit

        self.last_actions = {}
        self.hidden_states = np.zeros((n_agents, hidden_dim), dtype=np.float32)

        self.render_mode = render_mode
        self.cell_px = cell_px

        self.possible_agents = [f"agent_{i}" for i in range(n_agents)]
        self.agent_ids = {a: i for i, a in enumerate(self.possible_agents)} 

        self.agents = []
        self._seed_rng = np.random.default_rng(seed)
        self.world = World(size=size, n_robots=n_agents, map_seed=self.next_map_seed(), **world_kwargs)
        self.steps = 0
        self.last_specials = {}
        self._fig = None
        self.window_title = ""

        self.state_shows_actions=state_shows_actions
        self.collect_navigation_metrics= False

        self.reset_stats()
        
        self.max_tasks = self.world.target_n_tasks

        if state_mode == "grid":
            self.state_space = spaces.Box(
                0, 255, (GRID_CHANNELS, self.world.H, self.world.W), np.uint8
            )
        else:
            # robot positions + task slots + episode progress
            size = 2 * n_agents + self.max_tasks * TASK_FEATURES + 1

            if state_shows_actions:
                size += n_agents * (N_MOVES + N_SPECIAL)

            self.state_space = spaces.Box(0.0, 1.0, (size,), np.float32)


    def state(self):
        """
        Centralized critic state: 
        """
        if self.state_mode == "grid":
            return self.grid_state()
        
        return self.vector_state()
    
    def grid_state(self):
        """
        Minimal grid for the critic, one 0-255 channel each:
        blocked, robots, one per task type, task progress, task time left, episode progress.
        """
        world = self.world
        state = np.zeros(self.state_space.shape, dtype=np.uint8)

        c = 0 # channels

        # grid of blocked(255) and non-blocked(0)
        state[c] = world.blocked * np.uint8(255)
        c += 1

        # new channel/ grid for robot presence
        state[c] = world.robot_grid * np.uint8(255)
        c += 1

        # one channel per task type (TASK_VALUES holds each type's value in task_map)
        state[c:c + len(TaskType)] = (world.task_map[None] == TASK_VALUES) * np.uint8(255)
        c += len(TaskType)

        # encode progression and remaining lifetime.
        for t in world.tasks.values():
            square = (slice(t.y1, t.y1 + t.n), slice(t.x1, t.x1 + t.n))
            state[c][square] = round(255 * min(1.0, t.progress / t.work_required))
            state[c + 1][square] = round(255 * max(0.0, 1.0 - t.time_elapsed / t.lifetime))
        c += 2

        # encode episode progress (the whole channel holds one value)
        state[c] = round(255 * min(1.0, self.steps / self.max_steps))

        return state

    def vector_state(self):

        world = self.world
        state = np.zeros(self.state_space.shape, dtype=np.float32)
        
        # normalize postiitons
        row_scale, col_scale = max(world.H - 1, 1), max(world.W - 1, 1)
  
        for i in range(self.n_agents):
            r, c = world.robot_positions[i]
            state[2 * i] = r / row_scale
            state[2 * i + 1] = c / col_scale
 
        # for row and col robot
        robot_ocup = 2 * self.n_agents
        # short tasks and limit their number(precaution but theoretically hsouldnt be necessary)
        tasks = sorted(world.tasks.values(), key=lambda t: t.id)[:self.max_tasks]

        for slot, t in enumerate(tasks):
            # each task is represented by a set of features
            f = state[robot_ocup + slot * TASK_FEATURES:robot_ocup + (slot + 1) * TASK_FEATURES]
            f[0] = 1.0 # task slot occupied/ in use
            f[1] = t.y1 / row_scale # normalize start row
            f[2] = t.x1 / col_scale # normalized start col
            f[3] = t.n / world.max_task_size # normalize task spatial size
            f[4 + TASK_INDEX[t.task_type]] = 1.0 # one hot encoding for tasktype
            f[4 + len(TaskType)] = min(1.0, t.progress / t.work_required) # task progress
            f[5 + len(TaskType)] = max(0.0, 1.0 - t.time_elapsed / t.lifetime) # remaining lifetime
 
        # add prev actions to vector state
        if self.state_shows_actions:

            start = robot_ocup + self.max_tasks * TASK_FEATURES

            for robot_id, action in self.last_actions.items():
                state[start + robot_id * (N_MOVES + N_SPECIAL) + action] = 1.0

        state[-1] = min(1.0, self.steps / self.max_steps)
        
        return state
    
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):

        view = self.view
        obs =  {
            "terrain": spaces.Box(OUTSIDE, N_TERRAINS - 1, (view, view), np.int8),
            "robots": spaces.Box(0, 1, (view, view), np.int8),
            "tasks": spaces.Box(0, len(TaskType), (view, view), np.int8),
            "neighbors": spaces.Box(
                -np.inf, np.inf, (self.max_neighbors, self.hidden_dim), np.float32
            ),
        }
        
        if self.observe_task_status:
            obs["task_status"] = spaces.Box(0.0, 1.0, (view, view, 2), np.float32)
        
        if self.observe_actions:
            obs["robot_actions"] = spaces.Box(0, N_SPECIAL, (view, view), np.int8)
        
        if self.self_info_size() > 0:
            obs["self_info"] = spaces.Box(0.0, 1.0, (self.self_info_size(),), np.float32)

        if self.hide_task_types:
            obs["task_hidden"] = spaces.Box(0, 1, (view, view), np.int8)

        if self.message_positions:
            obs["neighbor_offsets"] = spaces.Box(
                -1.0, 1.0, (self.max_neighbors, 2), np.float32
            )

        # the sender of each message's slot
        if self.message_ids:
            obs["neighbor_ids"] = spaces.Box(
                -1, self.n_agents - 1, (self.max_neighbors,), np.int64
            )

        return spaces.Dict(obs)

    def self_info_size(self):
        return (self.n_agents if self.observe_id else 0) + (2 if self.observe_position else 0)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return  spaces.Discrete(N_MOVES + N_SPECIAL)
    
    def next_map_seed(self):
        return int(self._seed_rng.integers(2**63))
    
    def reset(self, seed=None, options=None):

        # ensure new map is generated per episode
        if seed is not None:
            self._seed_rng = np.random.default_rng(seed)

        map_seed = self.next_map_seed()
        
        self.world.reset(map_seed)

        # available agents
        self.agents = self.possible_agents[:]
        self.steps = 0
        self.last_specials = {}
        self.last_actions = {}
        self.hidden_states.fill(0.0)
        self.reset_stats()

        if seed is not None:

            for agent in self.possible_agents:
                self.action_space(agent).seed(seed + self.agent_ids[agent])

        observations = self.observe_all()
        infos = {agent: {} for agent in self.agents}

        return observations, infos
    
    def set_hidden_states(self, hidden_states):
        self.hidden_states[:] = hidden_states
    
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
        
        if self.collect_navigation_metrics:
            self.navigation_metrics.update(
            positions_before,
            self.world.robot_positions,
            self.world.tasks,
            self.view
        )

        # before age(), which removes finished tasks
        on_task = {robot_id: float(self.world.task_id_map[pos] >= 0)
                   for robot_id, pos in self.world.robot_positions.items()}

        # obtains reward for robot actions considering robot location
        team_reward, robot_rewards = self.world.age(specials)

        self.last_specials = specials
        self.last_actions = {self.agent_ids[agent]: int(a) for agent, a in actions.items()}
        self.steps += 1

        # undecided where and how to end episdes since infinite horizon
        truncated = self.steps >= self.max_steps
 
        rewards, infos = {}, {}

        # shaping only changes what the agents train on; episode_stats stay unshaped
        useful = self.world.last_useful
        team_find = self.find_bonus * sum(on_task.values()) if self.find_credit == "team" else 0.0
        shaped_team = team_reward + self.shaping_weight * sum(useful.values()) + team_find
        difference_pay = self.world.difference_pay() if self.reward_mode == "difference" else None

        for agent in self.agents:

            robot_id = self.agent_ids[agent]
            indiv = robot_rewards.get(robot_id, 0.0)
            own_shaping = self.shaping_weight * useful.get(robot_id, 0.0) + self.find_bonus * on_task[robot_id]
            shaped_indiv = indiv + own_shaping

            if self.reward_mode == "difference":
                rewards[agent] = difference_pay[robot_id] + own_shaping

            elif self.reward_mode == "task_progress":
                rewards[agent] = self.world.last_task_pay[robot_id] + own_shaping

            else:
                rewards[agent] = self.combine_reward(shaped_team, shaped_indiv)

                if self.reward_mode == "shared" and self.find_credit == "own":
                    rewards[agent] += self.find_bonus * on_task[robot_id]

            move_msg = messages.get(robot_id)
            a = int(actions.get(agent, ACTION_NAMES.index("STAY")))
 
            self.record(agent, a, move_msg, team_reward, indiv, rewards[agent])
            
            infos[agent] = {
                "action": ACTION_NAMES[a],
                "move": move_msg.name if move_msg is not None else None,
                "team_reward": team_reward,
                "individual_reward": indiv,
            }
        
        self.record_events(team_reward)
 
        terminations = {a: False for a in self.agents}
        truncations = {a: truncated for a in self.agents}

        if truncated:
            for agent in self.agents:
                infos[agent]["episode"] = self.agent_summary(agent)

        observations = self.observe_all()
 
        if self.render_mode == "human":
            self.render()

        if truncated:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def combine_reward(self, team, indiv):

        if self.reward_mode == "shared":
            return team
        
        if self.reward_mode == "individual":
            return indiv
        
        return self.team_weight * team + (1 - self.team_weight) * indiv
 
    def reset_stats(self):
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
            "coalitions": Counter(),          
            "progress_by_size": Counter(),  
            "setbacks": 0, # depr5ecated
        }
 
    def record(self, agent, a, move_msg, team, indiv, given):

        s = self.agent_stats[agent]
        s["action_counts"][ACTION_NAMES[a]] += 1
        s["history"].append(a)

        # consider improving logging to also log other errors
        if move_msg is not None and move_msg is not MovementMessage.VALID:
            s["blocked_moves"] += 1

        s["individual_reward"] += indiv
        s["reward"] += given
 
    def record_events(self, team_reward):

        self.episode_stats["team_reward"] += team_reward  # once per step, not per agent
        self.episode_stats["coalitions"].update(self.world.last_coalitions)
        self.episode_stats["progress_by_size"].update(self.world.last_progress_by_size)
        self.episode_stats["setbacks"] += getattr(self.world, "last_setbacks", 0)
        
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
    
    def observe_all(self):

        obs_radius = self.view // 2

        # padding necessary in case obs radius doesn't fit in map
        terrain = np.pad(self.world.terrain.astype(np.int8), obs_radius, constant_values=OUTSIDE)
        robots = np.pad(self.world.robot_grid.astype(np.int8), obs_radius)
        tasks = np.pad(self.world.task_map, obs_radius)

        if self.hide_task_types:
            
            task_ids = np.pad(self.world.task_id_map, obs_radius, constant_values=-1)
        
        nearby = self._nearby_robots()

    
        if self.observe_task_status:
            # how much of the task is done
            status_pad = ((obs_radius, obs_radius), (obs_radius, obs_radius), (0, 0))
            # how much time before task expire
            task_status = np.pad(self.task_status_map(), status_pad)

        if self.observe_actions:
            robot_actions = np.pad(self.robot_action_map(), obs_radius)

        # Used to scale positions and offsets into the range -1 to 1.
        map_scale = max(1, self.size - 1)
 
        obs = {}

        for agent in self.agents:

            # retrieve current robot's positions
            robot_id = self.agent_ids[agent]
            y, x = self.world.robot_positions[robot_id]
            obs_window = (slice(y, y + self.view), slice(x, x + self.view))

            # NOTE: neighbors is for buffer not NN nn is pooling
            neighbor_ids = np.flatnonzero(nearby[robot_id])
            neighbors = np.zeros((self.max_neighbors, self.hidden_dim), dtype=np.float32)
            neighbors[:len(neighbor_ids)] = self.hidden_states[neighbor_ids]

            obs[agent] = {
                "terrain": terrain[obs_window].copy(),
                "robots": robots[obs_window].copy(),
                "tasks": tasks[obs_window].copy(),
                "neighbors": neighbors,
            }

            if self.hide_task_types:
                own_task = int(self.world.task_id_map[y, x]) # -1 if not on a task     
                window_ids = task_ids[obs_window]
                hidden = (window_ids >= 0) & (window_ids != own_task)
                obs[agent]["tasks"][hidden] = 0
                obs[agent]["task_hidden"] = hidden.astype(np.int8)

            if self.observe_task_status:
                obs[agent]["task_status"] = task_status[obs_window].copy()

            if self.observe_actions:
                obs[agent]["robot_actions"] = robot_actions[obs_window].copy()

            if self.self_info_size() > 0:
                self_info = np.zeros(self.self_info_size(), dtype=np.float32)

                if self.observe_id:
                    self_info[robot_id] = 1.0

                if self.observe_position:
                    self_info[-2:] = y / map_scale, x / map_scale
                
                obs[agent]["self_info"] = self_info
        
            if self.message_positions:
                offsets = np.zeros((self.max_neighbors, 2), dtype=np.float32)

                for slot, neighbor in enumerate(neighbor_ids):
                    other_y, other_x = self.world.robot_positions[int(neighbor)]
                    offsets[slot] = (other_y - y) / map_scale, (other_x - x) / map_scale
                obs[agent]["neighbor_offsets"] = offsets

            if self.message_ids:
                ids = np.full(self.max_neighbors, -1, dtype=np.int64)
                ids[:len(neighbor_ids)] = neighbor_ids
                obs[agent]["neighbor_ids"] = ids
        
        return obs

    def task_status_map(self):
        """hld its fraction of task done and fraction of time left."""
        status = np.zeros((self.world.H, self.world.W, 2), dtype=np.float32)

        for task in self.world.tasks.values():
            cells = (slice(task.y1, task.y1 + task.n), slice(task.x1, task.x1 + task.n))
            status[cells] = (
                min(1.0, task.progress / task.work_required),
                max(0.0, 1.0 - task.time_elapsed / task.lifetime),
            )

        return status

    def robot_action_map(self):

        actions = np.zeros((self.world.H, self.world.W), dtype=np.int8)

        for robot_id, position in self.world.robot_positions.items():
            action = self.last_specials.get(robot_id)

            if action is not None:
                actions[position] = SPECIAL_ACTIONS.index(action) + 1

        return actions

    def _nearby_robots(self):
        """True if imn message range, set to view size"""
        positions = np.array([self.world.robot_positions[i] for i in range(self.n_agents)])
        distance = np.abs(positions[:, None] - positions[None]).max(axis=-1)
        nearby = distance <= self.neighbor_radius
        np.fill_diagonal(nearby, False)

        return nearby
    
    def render(self):

        # show sim on screen
        if self.render_mode == "human":
            frame = compose_frame(self, self.window_title)

            # initialize frame
            if self._fig is None:
                plt.ion()
                height, width = frame.shape[:2]
                self._fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
                ax = self._fig.add_axes((0, 0, 1, 1))
                ax.axis("off")
                self._im = ax.imshow(frame)

            # update frame
            else:
                self._im.set_data(frame)

            # control update speed
            plt.pause(1 / self.metadata["render_fps"])

            return None

        return self._render_frame()
  
    def _render_frame(self):
        return render_frame(self.world, self.last_specials, self.cell_px)
    
    def close(self):

        if self._fig is not None:
             
            plt.close(self._fig)
            self._fig = None

