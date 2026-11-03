from enum import Enum, auto
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Terrain:
    code: int
    blocking: bool
    color: str

class TerrainCodes(Enum):
    GRASS = Terrain(code=0, blocking=False, color="#a8d67c")
    TREE = Terrain(code=1, blocking=True, color="#24552c")
    RESIDENTIAL = Terrain(code=2, blocking=False, color="#d6c5a4")
    BUILDING = Terrain(code=3, blocking=True, color="#a65b4b")
 
    @property
    def code(self):
        return self.value.code
 
    @property
    def blocking(self):
        return self.value.blocking
 
    @property
    def walkable(self):
        return not self.value.blocking
 

BLOCKING_CODES = [t.code for t in TerrainCodes if t.blocking]
N_TERRAINS = len(TerrainCodes)
OUTSIDE = -1 
 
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

 
def generate_terrain(size, n_octaves=4, base_cells=3, amp_amplication_rate=1.1, seed=54):
    """Returns (noise, terrain, rng)."""
    rng = np.random.default_rng(seed=seed)

    noise = make_octaved_noise(
        size=size,
        rng=rng,
        n_octaves=n_octaves,
        base_cells=base_cells,
        amp_amplication_rate=amp_amplication_rate,
    )
 
    # just choosing the identity of the cell based on the noise
    # needs improvement
    terrain = np.full((size, size), TerrainCodes.GRASS.code, dtype=np.int8)
    terrain[(noise >= 0.50) & (noise < 0.55)] = TerrainCodes.TREE.code
    terrain[(noise >= 0.55) & (noise < 0.85)] = TerrainCodes.RESIDENTIAL.code
    terrain[noise >= 0.85] = TerrainCodes.BUILDING.code

    return noise, terrain, rng
 