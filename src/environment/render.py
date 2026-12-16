from src.environment.tasks import ActionType, TaskType
from src.environment.terrain import TerrainCodes
from src.environment.movement import ACTIONS

import numpy as np
from PIL import Image, ImageDraw, ImageFont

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

HEADER_PX, FOOTER_PX = 44, 44
WHITE, INK, MUTED = (255, 255, 255), (11, 11, 11), (82, 81, 78)
TASK_LABELS = {
    TaskType.FIRE_SUPPRESSION: "fire",
    TaskType.NUCLEAR_WASTE: "waste",
    TaskType.BUILDING_RESCUE: "rescue",
    TaskType.AGRICULTURAL_RESTORATION: "farm",
    TaskType.PATH_CLEARING: "path",
}
 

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


def compose_frame(env, title):
    # Made with Generative AI + Also used AI to fugure out the color configs
    world = render_frame(env.world, env.last_specials, env.cell_px)
    height, width = world.shape[:2]

    canvas = Image.new("RGB", (width, height + HEADER_PX + FOOTER_PX), WHITE)
    canvas.paste(Image.fromarray(world), (0, HEADER_PX))
    draw = ImageDraw.Draw(canvas)
    bold, small = ImageFont.load_default(size=15), ImageFont.load_default(size=12)

    completed = sum(env.episode_stats["completed"].values())
    expired = sum(env.episode_stats["expired"].values())
    draw.text((8, 5), title, fill=INK, font=bold)
    draw.text((8, 25), f"step {env.steps}/{env.max_steps}   tasks done {completed}   expired {expired}",
              fill=MUTED, font=small)

    x, y = 8, height + HEADER_PX + 7
    for task_type, label in TASK_LABELS.items():
        draw.rectangle((x, y + 2, x + 10, y + 12), fill=TASK_RGB[task_type])
        draw.text((x + 15, y), label, fill=MUTED, font=small)
        x += 25 + int(draw.textlength(label, font=small))

    x, y = 8, y + 18
    draw.rectangle((x, y + 2, x + 10, y + 12), fill=tuple(ROBOT_RGB))
    draw.text((x + 15, y), "robot", fill=MUTED, font=small)
    x += 25 + int(draw.textlength("robot", font=small))
    draw.rectangle((x, y + 2, x + 10, y + 12), fill=WHITE, outline=tuple(ROBOT_RGB))
    draw.text((x + 15, y), "robot using a special action", fill=MUTED, font=small)

    frame = np.asarray(canvas)
    return frame[: frame.shape[0] // 2 * 2, : frame.shape[1] // 2 * 2]
