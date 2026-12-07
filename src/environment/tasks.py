from collections import Counter
from dataclasses import dataclass, field
from enum import Enum, auto
import numpy as np

# idea 
class TaskType(Enum):
    FIRE_SUPPRESSION = auto()
    NUCLEAR_WASTE = auto()
    BUILDING_RESCUE = auto()
    AGRICULTURAL_RESTORATION = auto()
    PATH_CLEARING = auto()

class ActionType(Enum):
    EXTINGUISH = auto()
    SCAN = auto()
    CLEAR = auto()
    LIFT = auto()
    CLEAN = auto()
    STABILIZE = auto()
    PLANT = auto()
    WATER = auto()
    PUSH = auto()
    CUT = auto()

class TaskStatus(Enum):
    ACTIVE = auto()
    COMPLETED = auto()
    EXPIRED = auto()

@dataclass(frozen=True)
class ActionCombo:
    actions: tuple[ActionType, ...]
    progress: int

    @property
    def need(self):
        """How many of each action this combo uses, e.g. {LIFT: 2}."""
        return Counter(self.actions)
 
# NOTE: All task combos where generated with generative AI
LEVEL_1_COMBOS = {
    TaskType.FIRE_SUPPRESSION: [
        ActionCombo((ActionType.EXTINGUISH, ActionType.EXTINGUISH), 2),
        ActionCombo((ActionType.SCAN, ActionType.EXTINGUISH), 3),
        ActionCombo((ActionType.CLEAR, ActionType.EXTINGUISH), 4),
        ActionCombo((ActionType.CLEAR,), 1),
        ActionCombo((ActionType.EXTINGUISH,), 1),
        ActionCombo((ActionType.SCAN,), 1),
    ],
    TaskType.NUCLEAR_WASTE: [
        ActionCombo((ActionType.LIFT, ActionType.LIFT), 2),
        ActionCombo((ActionType.CLEAN, ActionType.LIFT), 3),
        ActionCombo((ActionType.SCAN, ActionType.CLEAN, ActionType.LIFT), 4),
        ActionCombo((ActionType.SCAN,), 1),
        ActionCombo((ActionType.CLEAN,), 1),
        ActionCombo((ActionType.LIFT,), 1),
    ],
    TaskType.BUILDING_RESCUE: [
        ActionCombo((ActionType.LIFT, ActionType.LIFT), 2),
        ActionCombo((ActionType.SCAN, ActionType.LIFT), 3),
        ActionCombo((ActionType.STABILIZE, ActionType.LIFT, ActionType.LIFT), 5),
    ],
    TaskType.AGRICULTURAL_RESTORATION: [
        ActionCombo((ActionType.PLANT, ActionType.PLANT), 2),
        ActionCombo((ActionType.PLANT, ActionType.WATER), 3),
        ActionCombo((ActionType.SCAN, ActionType.PLANT, ActionType.WATER), 5),
        ActionCombo((ActionType.SCAN,), 1),
        ActionCombo((ActionType.WATER,), 1),
        ActionCombo((ActionType.PLANT,), 1),
    ],
    TaskType.PATH_CLEARING: [
        ActionCombo((ActionType.CLEAR, ActionType.CLEAR), 2),
        ActionCombo((ActionType.PUSH, ActionType.CLEAR), 3),
        ActionCombo((ActionType.CUT, ActionType.LIFT), 4),
        ActionCombo((ActionType.SCAN, ActionType.CUT, ActionType.LIFT), 5),
        ActionCombo((ActionType.CLEAR,), 1),
        ActionCombo((ActionType.PUSH,), 1),
        ActionCombo((ActionType.CUT,), 1),
        ActionCombo((ActionType.LIFT,), 1),
    ],
}

LEVEL_2_COMBOS = {
    TaskType.FIRE_SUPPRESSION: [
        ActionCombo((ActionType.EXTINGUISH, ActionType.EXTINGUISH), 2),
        ActionCombo((ActionType.SCAN, ActionType.EXTINGUISH), 3),
        ActionCombo((ActionType.CLEAR, ActionType.EXTINGUISH), 4),
    ],
    TaskType.NUCLEAR_WASTE: [
        ActionCombo((ActionType.LIFT, ActionType.LIFT), 2),
        ActionCombo((ActionType.CLEAN, ActionType.LIFT), 3),
        ActionCombo((ActionType.SCAN, ActionType.CLEAN, ActionType.LIFT), 4),
    ],
    TaskType.BUILDING_RESCUE: [
        ActionCombo((ActionType.LIFT, ActionType.LIFT), 2),
        ActionCombo((ActionType.SCAN, ActionType.LIFT), 3),
        ActionCombo((ActionType.STABILIZE, ActionType.LIFT, ActionType.LIFT), 5),
    ],
    TaskType.AGRICULTURAL_RESTORATION: [
        ActionCombo((ActionType.PLANT, ActionType.PLANT), 2),
        ActionCombo((ActionType.PLANT, ActionType.WATER), 3),
        ActionCombo((ActionType.SCAN, ActionType.PLANT, ActionType.WATER), 5),
    ],
    TaskType.PATH_CLEARING: [
        ActionCombo((ActionType.CLEAR, ActionType.CLEAR), 2),
        ActionCombo((ActionType.PUSH, ActionType.CLEAR), 3),
        ActionCombo((ActionType.CUT, ActionType.LIFT), 4),
        ActionCombo((ActionType.SCAN, ActionType.CUT, ActionType.LIFT), 5),
    ],
}

LEVEL_3_COMBOS = {
    TaskType.FIRE_SUPPRESSION: [],
    TaskType.NUCLEAR_WASTE: [ActionCombo((ActionType.SCAN, ActionType.CLEAN, ActionType.LIFT), 4)],
    TaskType.BUILDING_RESCUE: [ActionCombo((ActionType.STABILIZE, ActionType.LIFT, ActionType.LIFT), 5)],
    TaskType.AGRICULTURAL_RESTORATION: [ActionCombo((ActionType.SCAN, ActionType.PLANT, ActionType.WATER), 5)],
    TaskType.PATH_CLEARING: [ActionCombo((ActionType.SCAN, ActionType.CUT, ActionType.LIFT), 5)],
}

LEVEL_4_COMBOS = {
    TaskType.FIRE_SUPPRESSION: [],
    TaskType.NUCLEAR_WASTE: [ActionCombo((ActionType.SCAN, ActionType.CLEAN, ActionType.LIFT, ActionType.LIFT), 6)],
    TaskType.BUILDING_RESCUE: [ActionCombo((ActionType.SCAN, ActionType.STABILIZE, ActionType.LIFT, ActionType.LIFT), 7)],
    TaskType.AGRICULTURAL_RESTORATION: [ActionCombo((ActionType.SCAN, ActionType.PLANT, ActionType.PLANT, ActionType.WATER), 7)],
    TaskType.PATH_CLEARING: [ActionCombo((ActionType.SCAN, ActionType.CUT, ActionType.LIFT, ActionType.CLEAR), 7)],
}

LEVEL_5_COMBOS = {
    TaskType.FIRE_SUPPRESSION: [],
    TaskType.NUCLEAR_WASTE: [ActionCombo(
        (ActionType.SCAN, ActionType.CLEAN, ActionType.CLEAN, ActionType.LIFT, ActionType.LIFT), 8)],
    TaskType.BUILDING_RESCUE: [ActionCombo(
        (ActionType.SCAN, ActionType.STABILIZE, ActionType.STABILIZE, ActionType.LIFT, ActionType.LIFT), 9)],
    TaskType.AGRICULTURAL_RESTORATION: [ActionCombo(
        (ActionType.SCAN, ActionType.PLANT, ActionType.PLANT, ActionType.WATER, ActionType.WATER), 9)],
    TaskType.PATH_CLEARING: [ActionCombo(
        (ActionType.SCAN, ActionType.CUT, ActionType.LIFT, ActionType.CLEAR, ActionType.PUSH), 9)],
}

LEVEL_COMBOS = {
    1: LEVEL_1_COMBOS,
    2: LEVEL_2_COMBOS,
    3: LEVEL_3_COMBOS,
    4: LEVEL_4_COMBOS,
    5: LEVEL_5_COMBOS,
}
COALITION_LEVELS = tuple(LEVEL_COMBOS)

REBALANCED_PROGRESS = {
    (TaskType.NUCLEAR_WASTE, (ActionType.CLEAN, ActionType.LIFT)): 4,
    (TaskType.NUCLEAR_WASTE, (ActionType.SCAN, ActionType.CLEAN, ActionType.LIFT)): 7,
    (TaskType.BUILDING_RESCUE, (ActionType.SCAN, ActionType.LIFT)): 4,
    (TaskType.BUILDING_RESCUE, (ActionType.STABILIZE, ActionType.LIFT, ActionType.LIFT)): 7,
    (TaskType.AGRICULTURAL_RESTORATION, (ActionType.PLANT, ActionType.WATER)): 4,
    (TaskType.AGRICULTURAL_RESTORATION, (ActionType.SCAN, ActionType.PLANT, ActionType.WATER)): 7,
    (TaskType.PATH_CLEARING, (ActionType.SCAN, ActionType.CUT, ActionType.LIFT)): 7,
    (TaskType.NUCLEAR_WASTE, (ActionType.SCAN, ActionType.CLEAN, ActionType.LIFT, ActionType.LIFT)): 10,
    (TaskType.BUILDING_RESCUE, (ActionType.SCAN, ActionType.STABILIZE, ActionType.LIFT, ActionType.LIFT)): 10,
    (TaskType.AGRICULTURAL_RESTORATION, (ActionType.SCAN, ActionType.PLANT, ActionType.PLANT, ActionType.WATER)): 10,
    (TaskType.PATH_CLEARING, (ActionType.SCAN, ActionType.CUT, ActionType.LIFT, ActionType.CLEAR)): 10,
    (TaskType.NUCLEAR_WASTE, (ActionType.SCAN, ActionType.CLEAN, ActionType.CLEAN, ActionType.LIFT, ActionType.LIFT)): 13,
    (TaskType.BUILDING_RESCUE, (ActionType.SCAN, ActionType.STABILIZE, ActionType.STABILIZE, ActionType.LIFT, ActionType.LIFT)): 13,
    (TaskType.AGRICULTURAL_RESTORATION, (ActionType.SCAN, ActionType.PLANT, ActionType.PLANT, ActionType.WATER, ActionType.WATER)): 13,
    (TaskType.PATH_CLEARING, (ActionType.SCAN, ActionType.CUT, ActionType.LIFT, ActionType.CLEAR, ActionType.PUSH)): 13,
}

COMBO_TABLE_NAMES = ("standard", "rebalanced")

USEFUL_ACTIONS = {
    level: {t: {a for cb_i in combos for a in cb_i.actions} for t, combos in table.items()}
    for level, table in LEVEL_COMBOS.items()
}


def combos_for(level, combo_table="standard"):

    if level not in LEVEL_COMBOS:
        raise ValueError(f"level must be one of {COALITION_LEVELS}, got {level}")
    
    if combo_table not in COMBO_TABLE_NAMES:
        raise ValueError(f"combo_table must be one of {COMBO_TABLE_NAMES}, got {combo_table!r}")

    table = {}

    for task_type, combos in LEVEL_COMBOS[level].items():

        scored = []

        for c_i in combos:

            progress = c_i.progress

            if combo_table == "rebalanced":
                progress = REBALANCED_PROGRESS.get((task_type, c_i.actions), c_i.progress)

            scored.append((tuple(c_i.need.items()), progress, len(c_i.actions)))

        scored.sort(key=lambda s: (-s[1], s[2]))
        table[task_type] = [(need, progress) for need, progress, _ in scored]

    return table


def task_types_for(level):
    return [t for t in TaskType if LEVEL_COMBOS[level][t]]


def progress_from_actions(combos, robot_actions):

    by_action = {}

    for robot_id, a_i in robot_actions:

        if a_i is not None:
            by_action.setdefault(a_i, []).append(robot_id)

    # count available robots
    remaining = sum(len(v) for v in by_action.values())
 
    total = 0
    credit = {}

    coalitions, progress_by_size = Counter(), Counter()

    for need, progress in combos:

        # robots only work on one task at time
        # if all robots have been assigned a task end loop
        if remaining == 0:
            break

        times = min(len(by_action.get(a, ())) // k for a, k in need)

        for _ in range(times):
            # determine how many coalitions can be formed
            members = [by_action[a].pop() for a, k in need for _ in range(k)]
            share = progress / len(members)

            for robot_id in members:
                credit[robot_id] = credit.get(robot_id, 0.0) + share

            remaining -= len(members)
            total += progress
            coalitions[len(members)] += 1
            progress_by_size[len(members)] += progress

    return total, credit, coalitions, progress_by_size
     
@dataclass
class Task:
    y1: int  
    x1: int
    n: int
    task_type: TaskType
    work_required: int             
    lifetime: int = 100           
    completion_bonus: float = 10.0
    expire_penalty: float = -5.0
    level: int = 1
    combos: list = field(default_factory=list, repr=False)
    last_coalitions: Counter = field(default_factory=Counter, repr=False)
    last_progress_by_size: Counter = field(default_factory=Counter, repr=False)
    progress: int = 0
    time_elapsed: int = 0
    tid: int = -1
    window: tuple = field(default=None, repr=False)
    bump: np.ndarray = field(default=None, repr=False)
    contributions: dict = field(default_factory=dict, repr=False)

    def contains(self, pos):
        row, col = pos
        return self.y1 <= row < self.y1 + self.n and self.x1 <= col < self.x1 + self.n

    def age(self, robot_actions):
        self.time_elapsed += 1

        gained, credit, self.last_coalitions, self.last_progress_by_size = progress_from_actions(
            self.combos, robot_actions
        )
        self.progress += gained
    
        # track cumulative contribution
        for robot_id, c in credit.items():
            self.contributions[robot_id] = self.contributions.get(robot_id, 0.0) + c
 
        if self.progress >= self.work_required:
            total = sum(self.contributions.values())

            # distribute completion bonus
            for robot_id, c in self.contributions.items():
                credit[robot_id] = credit.get(robot_id, 0.0) + self.completion_bonus * c / total
            
            return TaskStatus.COMPLETED, float(gained) + self.completion_bonus, credit
        
        if self.time_elapsed >= self.lifetime:
            return TaskStatus.EXPIRED, float(gained) + self.expire_penalty, credit
        
        return TaskStatus.ACTIVE, float(gained), credit
    
    