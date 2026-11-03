from enum import Enum, auto


class MovementMessage(Enum):
    OUT_OF_BOUNDS = auto()
    BLOCKED_POINT = auto()
    CLAIMED_POS = auto()
    VALID = auto()


class Direction(Enum):
    UP    = (-1, 0)
    DOWN  = (1, 0)
    LEFT  = (0, -1)
    RIGHT = (0, 1)
    STAY  = (0, 0) 

    def __init__(self, dr, dc):
        self.dr = dr
        self.dc = dc
    
    def apply(self, pos):
        r, c = pos
        return (r + self.dr, c + self.dc)

ACTIONS = list(Direction)
 
