from math import sqrt
from typing import Any, Dict, List, Tuple
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, model_validator

from camera.camera import Camera

def sample_single(ref: Camera, target: Camera, at_point: NDArray[np.float64], depth: float) -> NDArray[np.float64]:
    """Samples from target image at the given depth
    """
    if depth < 0.:
        raise ValueError(f"depth={depth} cannot be less than 0")

    direction = ref.R.T @ np.linalg.inv(ref.K) @ at_point
    point_3d = ref.C.flatten() + depth * direction

    return target.project_world_points(np.asarray([point_3d]))[0]

class NonUniformSpaceSampler(BaseModel):
    """Implementation of the appendix from the paper."""

    r: int = Field(ge=1, default=1)  # "pixel step" : by how much pixels we jump between samples
    ref: Camera
    target: Camera

    # def sample_single(self, at_point: NDArray[np.float64], depth: float) -> NDArray[np.float64]:
    #     """Samples from target image at the given depth
    #     """
    #     if depth < 0.:
    #         raise ValueError(f"depth={depth} cannot be less than 0")

    #     direction = self.ref.R.T @ np.linalg.inv(self.ref.K) @ at_point
    #     point_3d = self.ref.C + depth * direction

    #     return self.target.project_world_points(np.asarray([point_3d]))[0]

    def sample_uniform(self, at_point: NDArray[np.float64], min_depth: float, max_depth: float) -> tuple[NDArray[np.int32], NDArray[np.float64], NDArray[np.float64]]:
        """Samples uniformly from target image along the epipolar line
        """
        if min_depth < 0.:
            raise ValueError(f"min_depth={min_depth} cannot be less than 0")
        if min_depth > max_depth:
            raise ValueError(f"min_depth={min_depth} cannot be greater than max_depth={max_depth}")

        image_points: list[tuple[int, int]] = []
        points_3d: list[NDArray[np.float64]] = []
        depths: list[np.float64] = []

        # Let's call the ray backprojected from point_location on camera ref: X

        # a = K1 @ R1 @ R0^T @ K0_inv @ x (3x1 vector)
        # This is the direction of X, projected onto camera target
        a = self.target.K @ self.target.R @ self.ref.R.T @ np.linalg.inv(self.ref.K) @ at_point

        # b = K1 @ R1 @ (C0 - C1) (3x1 vector)
        # This is the origin of X, projected onto camera target
        b: NDArray[np.float64] = (self.target.K @ self.target.R @ (self.ref.C - self.target.C)).flatten()

        # This is the depth of the world point depth_min along X, from camera target
        w_min: np.float64 = min_depth * a[2] + b[2]  

        # These are the projections onto camera target of the min and max depth along X
        u_min: np.float64 = (min_depth * a[0] + b[0])/w_min
        v_min: np.float64 = (min_depth * a[1] + b[1])/w_min

        u_max: np.float64 = (max_depth * a[0] + b[0])/(max_depth * a[2] + b[2])
        v_max: np.float64 = (max_depth * a[1] + b[1])/(max_depth * a[2] + b[2])

        # Slope of the epipolar line on camera target
        dl = sqrt((u_max - u_min)**2 + (v_max - v_min)**2)
        du = (u_max - u_min)/dl
        dv = (v_max - v_min)/dl
        
        w = w_min                           # Current depth from camera target
        depth = np.float64(min_depth)       # Current depth from camera ref (what we need)
        u, v = u_min, v_min                 # Current image coords in camera target
        K0_inv_x = np.linalg.inv(self.ref.K) @ at_point

        while depth < max_depth:
            X = depth * (self.ref.R.T @ K0_inv_x) + self.ref.C.flatten()  # 3D world point at `depth` along X

            image_points.append((round(v), round(u)))
            points_3d.append(X)
            depths.append(depth)

            # Calculate depth difference (these two are equal, just choose depending on 
            # if using du would error due to vertical epipolar line)
            if abs(du) != 0:
                delta_depth: np.float64 = (w * self.r * du) / (a[0] - a[2] * (u + self.r * du))
            else:
                delta_depth: np.float64 = (w * self.r * dv) / (a[1] - a[2] * (v + self.r * dv))

            depth += delta_depth
            u += self.r * du
            v += self.r * dv
            w = depth * a[2] + b[2]

        return np.asarray(image_points), np.asarray(points_3d), np.asarray(depths)