from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from skimage.measure import marching_cubes as sk_marching_cubes


class IsosurfaceHelper(nn.Module):
    points_range: Tuple[float, float] = (0, 1)

    @property
    def grid_vertices(self) -> torch.FloatTensor:
        raise NotImplementedError


class MarchingCubeHelper(IsosurfaceHelper):
    def __init__(self, resolution: int) -> None:
        super().__init__()
        self.resolution = resolution
        self._grid_vertices: Optional[torch.FloatTensor] = None

    @property
    def grid_vertices(self) -> torch.FloatTensor:
        if self._grid_vertices is None:
            x, y, z = (
                torch.linspace(*self.points_range, self.resolution),
                torch.linspace(*self.points_range, self.resolution),
                torch.linspace(*self.points_range, self.resolution),
            )
            x, y, z = torch.meshgrid(x, y, z, indexing="ij")
            verts = torch.cat(
                [x.reshape(-1, 1), y.reshape(-1, 1), z.reshape(-1, 1)], dim=-1
            ).reshape(-1, 3)
            self._grid_vertices = verts
        return self._grid_vertices

    def forward(
        self,
        level: torch.FloatTensor,
    ) -> Tuple[torch.FloatTensor, torch.LongTensor]:
        # Note: TripoSR passes -(density - threshold), so -level = (density - threshold) > 0 inside object.
        vol = (-level).detach().cpu().numpy().reshape(self.resolution, self.resolution, self.resolution).astype(np.float32)
        # Pad 1-voxel exterior (-1.0) so Marching Cubes always yields a 100% closed watertight surface!
        vol_pad = np.pad(vol, ((1, 1), (1, 1), (1, 1)), mode="constant", constant_values=-1.0)
        v_np, f_np, _, _ = sk_marching_cubes(vol_pad, level=0.0)
        # Undo 1-voxel padding offset; skimage returns (i,j,k) = (x,y,z) directly matching indexing='ij'
        v_np = (v_np - 1.0) / (self.resolution - 1.0)
        # Flip winding so normals point outward (density > 0 inside -> gradient points inward)
        f_np = f_np[:, [0, 2, 1]].copy()
        v_pos = torch.from_numpy(v_np.astype(np.float32))
        t_pos_idx = torch.from_numpy(f_np.astype(np.int64))
        return v_pos.to(level.device), t_pos_idx.to(level.device)
