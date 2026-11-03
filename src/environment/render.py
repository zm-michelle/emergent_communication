from src.environment.tasks import ActionType, TaskType
from src.environment.terrain import TerrainCodes
from src.environment.movement import ACTIONS

import numpy as np

def _hex_to_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
 
N_MOVES = len(ACTIONS)
SPECIAL_ACTIONS = list(ActionType)
N_SPECIAL = len(SPECIAL_ACTIONS)

OUTSIDE = -1

TERRAIN_RGB = np.array(
    [_hex_to_rgb(t.value.color) for t in sorted(TerrainCodes, key=lambda t: t.code)],
    dtype=np.uint8,
)
TASK_RGB = {
    TaskType.FIRE_SUPPRESSION: (235, 80, 40),
    TaskType.NUCLEAR_WASTE: (190, 230, 30),
    TaskType.BUILDING_RESCUE: (40, 120, 235),
    TaskType.AGRICULTURAL_RESTORATION: (150, 95, 30),
    TaskType.PATH_CLEARING: (160, 70, 200),
}
ROBOT_RGB = np.array((20, 20, 20), dtype=np.uint8)
ROBOT_WORKING_RGB = np.array((255, 255, 255), dtype=np.uint8)
 

def render_frame(world, last_specials, cell_px=12):
    """
    Args:
        world
        last_specials
        cell_px: number of pixels to represnt one grid cell

    Desc:

    RGB image of the world: 
    - terrain
    - tasks (tinted square, black border when close to expiring) 
    - robots (white while special actions).
    """
   
    img = TERRAIN_RGB[world.terrain]
    img = np.repeat(np.repeat(img, cell_px, axis=0), cell_px, axis=1)
 
    for task in world.tasks.values():
        # top left corner in pixels
        y0, x0, size = task.y1 * cell_px, task.x1 * cell_px, task.n * cell_px
        
        # task block (square)
        block = img[y0:y0 + size, x0:x0 + size]

        color = np.array(TASK_RGB[task.task_type], dtype=np.float32)
        block[:] = (0.45 * block + 0.55 * color).astype(np.uint8)

        # border depending on remaining lifespan
        border = color.astype(np.uint8) if task.time_elapsed <= 0.75 * task.lifetime else 0
        block[0, :] = block[-1, :] = block[:, 0] = block[:, -1] = border
        # progress indicator
        done = int(size * min(1.0, task.progress / task.work_required))
        block[1:3, 1:1 + done] = 255
 
    # draw robots
    pad = max(1, cell_px // 5)
    
    for robot_id, (y, x) in world.robot_positions.items():
        # determine robot color depending on actions
        working = last_specials.get(robot_id) is not None
        img[y * cell_px + pad:(y + 1) * cell_px - pad, x * cell_px + pad:(x + 1) * cell_px - pad] = (
            ROBOT_WORKING_RGB if working else ROBOT_RGB
        )

    return img