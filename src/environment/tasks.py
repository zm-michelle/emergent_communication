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
 
TASK_COMBOS = {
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
 
combo_table = {
    t: [
        (tuple(Counter(cb.actions).items()), cb.progress)
        for cb in sorted(combos, key=lambda cb: (-cb.progress, len(cb.actions)))
    ]
    for t, combos in TASK_COMBOS.items()
}

def progress_from_actions(task_type, robot_actions):

    by_action = {}

    for rid, a in robot_actions:

        if a is not None:
            by_action.setdefault(a, []).append(rid)

    # count available robots
    remaining = sum(len(v) for v in by_action.values())
 
    total = 0
    credit = {}

    for need, progress in combo_table[task_type]:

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

    return total, credit
     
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
    progress: int = 0
    time_elapsed: int = 0
    tid: int = -1
    window: tuple = field(default=None, repr=False)
    bump: np.ndarray = field(default=None, repr=False)
    contributions: dict = field(default_factory=dict, repr=False)

    def contains(self, pos):
        pr, pc = pos
        return self.y1 <= pr < self.y1 + self.n and self.x1 <= pc < self.x1 + self.n

    def age(self, robot_actions):
        self.time_elapsed += 1

        gained, credit = progress_from_actions(self.task_type, robot_actions)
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