import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, Circle
from enum import Enum, auto
from dataclasses import dataclass
import random
from collections import Counter
from src.environment.tasks import (
    COALITION_LEVELS, USEFUL_ACTIONS, Task, TaskStatus, TaskType, combos_for, progress_from_actions,
    task_types_for,
)
from src.environment.terrain import TerrainCodes, generate_terrain
from src.environment.movement import MovementMessage, Direction, ACTIONS

def box_sums(grid, n):
    """Calculate sum of every n x n square """

    psum_matrix = np.zeros((grid.shape[0] + 1, grid.shape[1] + 1))

    # calculate horizontal and vertical cumulative sums
    psum_matrix[1:, 1:] = np.cumsum(np.cumsum(grid, axis=0), axis=1)
    
    # Calculate actual using prefix sum matrix
    return psum_matrix[n:, n:] - psum_matrix[:-n, n:] - psum_matrix[n:, :-n] + psum_matrix[:-n, :-n]

def task_count(n_robots, n_tasks=0):

    return n_tasks if n_tasks > 0 else max(3, n_robots // 5)


def completion_pay(task, delay_discount):
 
    if not delay_discount:
        return task.completion_bonus
    
    time_left = max(0.0, 1.0 - task.time_elapsed / task.lifetime)
    
    return task.completion_bonus * time_left

class World:
    def __init__(
            self,
            size,
            n_octaves=4,
            base_cells=4,
            amp_amplication_rate=1.1,
            n_robots=8,
            map_seed=None,
            crowd_sigma=5.0,
            crowd_strength=4.0,  
            min_task_size=1,
            max_task_size=5,
            task_lifetime=100,
            work_required=100,
            min_coalition=1,
            lower_level_prob=0.0,
            lowest_level=1,
            shaping_team_only=False,
            pay_completion_bonus=False, 
            delay_discount=False, 
            combo_table="standard",
            combo_bonus=0.0, 

        ):

        self.combo_table = combo_table
        self.combo_bonus = combo_bonus

        self.terrain_params = dict(
            size=size,
            n_octaves=n_octaves,
            base_cells=base_cells,
            amp_amplication_rate=amp_amplication_rate,
        )
     
        self.n_robots = n_robots
        # try to hold ~ n_robots/5 tasks at the time
        self.target_n_tasks = max(3, n_robots // 5) 
  
        self.crowd_sigma = crowd_sigma
        self.crowd_strength = crowd_strength
        self.R = int(np.ceil(3 * crowd_sigma)) 

        self.min_task_size = min_task_size
        self.max_task_size = max_task_size
        self.task_lifetime = task_lifetime
        self.work_required = work_required
        self.pay_completion_bonus = pay_completion_bonus
        self.shaping_team_only = shaping_team_only
 
        if min_coalition not in COALITION_LEVELS:
            raise ValueError(f"min_coalition must be one of {COALITION_LEVELS}")
        
        if min_task_size ** 2 < min_coalition:
            raise ValueError(f"min_task_size={min_task_size} can't fit a coalition of {min_coalition} robots")
        
        self.min_coalition = min_coalition
        self.task_types = task_types_for(min_coalition)
 
        if not 0.0 <= lower_level_prob <= 1.0:
            raise ValueError("lower_level_prob must be between 0 and 1")
        if not 1 <= lowest_level <= min_coalition:
            raise ValueError(f"lowest_level must be between 1 and min_coalition ({min_coalition})")
        if lower_level_prob > 0 and lowest_level == min_coalition:
            raise ValueError(f"lower_level_prob needs a level below {min_coalition}: lower lowest_level")
        self.lower_level_prob = lower_level_prob
        self.lower_levels = list(range(lowest_level, min_coalition)) if lower_level_prob > 0 else []
        # a majority pct of tasks will be of the level assigned but a smaller pct will be allowed to be smaller
        self.task_types_by_level = {
            level: task_types_for(level) for level in [min_coalition] + self.lower_levels
        }
        self.combos = {level: combos_for(level, combo_table) for level in self.task_types_by_level}

        self._kernels = {} # for caching

        self.reset(map_seed)
 
 
    def reset(self, map_seed=None):

        # needed to ensure unique environment each turn
        if map_seed is None:
            map_seed = int(np.random.SeedSequence().generate_state(1, np.uint64)[0])

        self.map_seed = map_seed
  
        self.noise, self.terrain, self.rng = generate_terrain(seed=map_seed, **self.terrain_params)
        self.H, self.W = self.terrain.shape
        blocking_codes = [t.value.code for t in TerrainCodes if t.value.blocking]
        self.blocked = np.isin(self.terrain, blocking_codes)
        # Coordinates of every walkable cell, cached once
        self.free_rows, self.free_cols = np.nonzero(~self.blocked)

        self.valid_squares = {
            n: box_sums(self.blocked, n) == 0
            for n in range(self.min_task_size, self.max_task_size + 1)
        }
        self.robot_grid = np.zeros((self.H, self.W), dtype=bool)
        self.robot_positions = self.randomly_spawn_robots(self.n_robots)
 
        self.tasks = {} 
        self._next_task_id = 0
        self.task_map = np.zeros((self.H, self.W), dtype=np.int8)
        self.task_id_map = np.full((self.H, self.W), -1, dtype=np.int32) # -1 none, else task id
        self.last_events = []
        self.last_useful = {}
        self.last_work = []
        self.last_coalitions = Counter()
        self.last_progress_by_size = Counter()
        self.crowding = np.zeros((self.H, self.W), dtype=np.float64)

        self.replenish_tasks()

    def randomly_spawn_robots(self, n_robots):
        "Randomly place robots on free cells"

        n_free = len(self.free_rows)

        if n_robots > n_free:
            raise ValueError("More robots than free cells")
        
        idx = self.rng.choice(n_free, n_robots, replace=False)
        robot_positions = {}

        for robot_id, i in enumerate(idx):
            pos = (int(self.free_rows[i]), int(self.free_cols[i]))
            robot_positions[robot_id] = pos
            self.robot_grid[pos] = True

        return robot_positions
     
    def _get_kernel(self, n):

        if n not in self._kernels:

            pad_with = self.R  
            cells = np.arange(n + 2 * pad_with)
            # 1D distance to the center of task
            dist_to_task = np.maximum(np.maximum(pad_with - cells, cells - (pad_with + n - 1)), 0)
            # convert distances to gaussian weights
            gaussian_1d = np.exp(-(dist_to_task**2) / (2 * self.crowd_sigma**2))

            self._kernels[n] = np.outer(gaussian_1d, gaussian_1d)

        return self._kernels[n]
    
    def _place_kernel(self, task):
        "Return aligned grid and kernel slices for a task."
        kernel = self._get_kernel(task.n)

        # Caculate where the kernel starts
        kernel_top, kernel_left = task.y1 - self.R, task.x1 - self.R 
 
        row_start = max(0, kernel_top)
        col_start = max(0, kernel_left)
        
        row_start = max(0, kernel_top)
        col_start = max(0, kernel_left)
        row_end = min(self.H, kernel_top + kernel.shape[0])
        col_end = min(self.W, kernel_left + kernel.shape[1])

        kernel_row_start = row_start - kernel_top
        kernel_col_start = col_start - kernel_left

        height = row_end - row_start
        width = col_end - col_start

        visible_kernel = kernel[
            kernel_row_start:kernel_row_start + height,
            kernel_col_start:kernel_col_start + width
        ]

        grid_bounds = (row_start, row_end, col_start, col_end)

        return grid_bounds, visible_kernel
    
    def _task_slice(self, task):
        "Helpet func"
        return (slice(task.y1, task.y1 + task.n), slice(task.x1, task.x1 + task.n))
    
    def add_task(self, task):
        """Incremental update """

        window, piece = self._place_kernel(task)
        task.window, task.bump = window, piece
        r0, r1, c0, c1 = window
        # place kernel in crowding grid
        self.crowding[r0:r1, c0:c1] += piece
 
        task.id = self._next_task_id
        self._next_task_id += 1
        self.task_map[self._task_slice(task)] = task.task_type.value
        self.task_id_map[self._task_slice(task)] = task.id
        self.tasks[task.id] = task

    def remove_task(self, task):

        r0, r1, c0, c1 = task.window
        self.crowding[r0:r1, c0:c1] -= task.bump
        np.maximum(self.crowding[r0:r1, c0:c1], 0.0, out=self.crowding[r0:r1, c0:c1])
        self.task_map[self._task_slice(task)] = 0
        self.task_id_map[self._task_slice(task)] = -1
        del self.tasks[task.id]

     
    def score_cells(self):
        """Spawn weight per cell: ~1 far from every task, near 0 close to a task."""

        return np.exp(-self.crowd_strength * self.crowding)
    
    def spawn_task(self):
        """ 
        Sample free gaussian cells
        Based on the terrain choose a valid tasks randomly
        """

        # choose random task type: could use improvedment based on terrain
        level = self.draw_task_level()
        types = self.task_types_by_level[level]
        task_type = types[int(self.rng.integers(len(types)))]

        # choose random task size
        n = int(self.rng.integers(self.min_task_size, self.max_task_size + 1))
        
        if n > self.H or n > self.W:
            return None
         
        
        h = n // 2
        rows, cols = self.H - n + 1, self.W - n + 1 

        allowed_cells = (
            self.valid_squares[n]
            & (box_sums(self.task_map > 0, n) == 0)
            & (box_sums(self.robot_grid,n) == 0)
        )

        # score based on crowding grid
        scores = self.score_cells()[h:h + rows, h:h + cols]
        crowding_grid = np.where(allowed_cells, scores, 0.0).ravel()
 
        weight_sum = crowding_grid.sum()

        if weight_sum == 0:
            return None 

        # randomly cchose pos
        chosen = self.rng.choice(crowding_grid.size, p=crowding_grid / weight_sum)
        # convert to coords
        top, left = divmod(int(chosen), cols)
        
        return Task(
            y1=top, 
            x1=left, 
            n=n, 
            task_type=task_type,
            work_required=self.work_required,
            lifetime=self.task_lifetime,
            level=level,
            combos=self.combos[level][task_type],
            
        )
    
    def draw_task_level(self):

        if not self.lower_levels:
            return self.min_coalition

        if self.rng.random() >= self.lower_level_prob:
            return self.min_coalition

        return self.lower_levels[int(self.rng.integers(len(self.lower_levels)))]

    def replenish_tasks(self):
        """
        
        """
        for _ in range(self.target_n_tasks - len(self.tasks)):
            task = self.spawn_task()
            if task is not None:
                 
                self.add_task(task)
    
    def age(self, robot_actions):
        """
        Determine whichr obots are workig on which tasks,
          update tasks, distribute rewards remove finishe or 
          expired tasks and spawn replacements
        """
        actions_in = {task_id: [] for task_id in self.tasks}
        workers_on = {task_id: [] for task_id in self.tasks}
        self.last_useful = {}

        for robot_id, pos in self.robot_positions.items():
            
            action = robot_actions.get(robot_id)

            if action is None  :
                continue   # idle

            # in which task id loc the robot is
            task_id = int(self.task_id_map[pos])

            if task_id >= 0:

                actions_in[task_id].append((robot_id, action))
                task = self.tasks[task_id]

                if action in USEFUL_ACTIONS[task.level][task.task_type]:
                    workers_on[task_id].append(robot_id)

        for task_id, workers in workers_on.items():

            team = self.tasks[task_id].level

            for robot_id in workers:
                self.last_useful[robot_id] = min(len(workers), team) / team
                 
        running_reward = 0.0
        robot_rewards = {rid: 0.0 for rid in self.robot_positions}
        self.last_coalitions = Counter()
        self.last_progress_by_size = Counter()
        self.last_events = [] 
        self.last_work = [
            (task.combos, actions_in[task_id]) for task_id, task in self.tasks.items() if actions_in[task_id]
        ]

        for task_id, task in list(self.tasks.items()):

            status, score, credit = task.age(actions_in[task_id])
            running_reward += score
            self.last_coalitions.update(task.last_coalitions)
            self.last_progress_by_size.update(task.last_progress_by_size)

            for robot_id, c in credit.items():
                robot_rewards[robot_id] += c

            # to remove expired tasks
            if status != TaskStatus.ACTIVE:
                self.last_events.append((task_id, task.task_type, status))
                self.remove_task(task)

        self.replenish_tasks()

        return running_reward, robot_rewards

    def difference_pay(self):
        pay = {robot_id: 0.0 for robot_id in self.robot_positions}

        for combos, actions in self.last_work:
            total = progress_from_actions(combos, actions)[0]
            if total == 0:
                continue

            for i, (robot_id, _) in enumerate(actions):
                without_robot = actions[:i] + actions[i + 1:]
                pay[robot_id] += total - progress_from_actions(combos, without_robot)[0]

        return pay
     
   
    def update_robot_coords(self, new_robot_movements):
        # Havent considered dead robots yet
    
        messages = {}
        robot_ids = list(new_robot_movements.keys())

        # no robot gets permanent priority
        order = self.rng.permutation(robot_ids)

        for robot_id in order:
            robot_id = int(robot_id)
            direction = new_robot_movements[robot_id]
            cur_pos: tuple[int, int] = self.robot_positions[robot_id] 
            new_pos = direction.apply(cur_pos)
      

            if direction is Direction.STAY:
                msg = MovementMessage.VALID

            # check in bounds
            elif not self.in_bounds(new_pos):
                msg = MovementMessage.OUT_OF_BOUNDS
                
            # check its non blocking position
            elif self.is_blocking(new_pos):
                msg = MovementMessage.BLOCKED_POINT
            
            # check there are no other robots there
            elif self.check_pos_claimed(new_pos):
                msg = MovementMessage.CLAIMED_POS

            else:
                msg = MovementMessage.VALID
                self.robot_grid[cur_pos] = False
                self.robot_grid[new_pos] = True
                self.robot_positions[robot_id] = new_pos

            messages[robot_id] = msg
        return messages
    
    def in_bounds(self, pos):
        row, col = pos
        return 0 <= row < self.H and 0 <= col < self.W
 
    def is_blocking(self, pos):
        return bool(self.blocked[pos])
 
    def check_pos_claimed(self, pos):
        return bool(self.robot_grid[pos])
     
    
    
    
    
def upsample(coarse, size):
    coarse_height, coarse_width = coarse.shape

    ys = np.linspace(0, coarse_height - 1, size)
    xs = np.linspace(0, coarse_width - 1, size)

    # obtain lower and higher end of the new split values
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, coarse_height - 1)
    x1 = np.minimum(x0 + 1, coarse_width - 1)

    ty = np.expand_dims((ys - y0), axis=1) 
    tx = np.expand_dims((xs - x0), axis=0)

    # calculate upper and lower bounds through horizontal interpolation
    upper_interpolated = coarse[y0][:, x0] * (1 - tx) + coarse[y0][:, x1] * tx
    lower_interpolated = coarse[y1][:, x0] * (1 - tx) + coarse[y1][:, x1] * tx

    # interpolate vertically between lower and upper interpolations
    return upper_interpolated * (1 - ty) + lower_interpolated * ty

def make_octaved_noise(size, rng, n_octaves, base_cells, amp_amplication_rate=0.5):
    
    noised_grid = np.zeros((size, size))
    amp, amp_counter = 1, 0

    for octave in range(n_octaves):

        # how much detail per area
        cells = base_cells * (2 ** octave) + 1

        noised_grid += amp * upsample(rng.random((cells, cells)), size)
        amp_counter += amp
        amp *= amp_amplication_rate

    # to keep noise between 1-0
    noised_grid /= amp_counter
    normalized_grid = (noised_grid - noised_grid.min()) / (noised_grid.max() - noised_grid.min() + 1e-9)
    return normalized_grid
 
def draw_map(terrain, rng):
    size = terrain.shape[0]

    fig, ax = plt.subplots(figsize=(10, 10))
  
    terrain_colors = {
       0:  "#a8d67c",  # grass
        1: "#24552c", # trees
        2: "#a8d67c",# "#d6c5a4",   # residential
       3:  "#a65b4b" # house
    }
    cmap = ListedColormap(list(terrain_colors.values()))
    ax.imshow(
        terrain,
        cmap=cmap,
        vmin=0,
        vmax=4,
        origin="lower",
        interpolation="nearest"
    )
 
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_aspect("equal")
    ax.set_title("Procedurally Generated Environment")

    plt.show()

 
if __name__ == "__main__":
    pass
