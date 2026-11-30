from math import sqrt
from sqlite3 import DataError
from typing import Any, Dict, List, Tuple
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, model_validator

from camera.camera import Camera


class NonUniformSpaceSampler(BaseModel):
    """Implementation of the appendix from the paper."""

    r: int = Field(ge=1, default=1)  # "pixel step" : by how much pixels we jump between samples
    ref: Camera
    target: Camera
    point_location: NDArray[np.float64]
    depth_min: float = Field(ge=0)
    depth_max: float

    @model_validator(mode="after")
    def verify(self):
        if self.depth_min > self.depth_max:
            raise DataError("depth_min =< depth_max", "depth_min > depth_max")

        return self

    def compute_discretization_step(self, depth: float, u: float, v: float, w: float, a: NDArray[np.float64], du: float, dv: float) -> float:
        if abs(du) != 0:
            return float((w * self.r * du) / (a[0] - a[2] * (u + self.r * du)))
        else:
            return float((w * self.r * dv) / (a[1] - a[2] * (v + self.r * dv)))

    def sample(self):
        output = []

        # Let's call the ray backprojected from point_location on camera ref: X

        # a = K1 @ R1 @ R0^T @ K0_inv @ x (3x1 vector)
        # This is the direction of X, projected onto camera target
        a = self.target.K @ self.target.R @ self.ref.R.T @ np.linalg.inv(self.ref.K) @ self.point_location

        # b = K1 @ R1 @ (C0 - C1) (3x1 vector)
        # This is the origin of X, projected onto camera target
        b = (self.target.K @ self.target.R @ (self.ref.C - self.target.C)).flatten()

        # This is the depth of the world point depth_min along X, from camera target
        w_min = self.depth_min * a[2] + b[2]  

        # These are the projections onto camera target of the min and max depth along X
        u_min = (self.depth_min * a[0] + b[0])/w_min
        v_min = (self.depth_min * a[1] + b[1])/w_min

        u_max = (self.depth_max * a[0] + b[0])/(self.depth_max * a[2] + b[2])
        v_max = (self.depth_max * a[1] + b[1])/(self.depth_max * a[2] + b[2])

        # Slope of the epipolar line on camera target
        dl = sqrt((u_max - u_min)**2 + (v_max - v_min)**2)
        du = (u_max - u_min)/dl
        dv = (v_max - v_min)/dl
        
        w = w_min                # Current depth from camera target
        depth = self.depth_min   # Current depth from camera ref (what we need)
        u, v = u_min, v_min      # Current image coords in camera target
        K0_inv_x = np.linalg.inv(self.ref.K) @ self.point_location

        while depth < self.depth_max:
            X = depth * (self.ref.R.T @ K0_inv_x) + self.ref.C.flatten()  # 3D world point at `depth` along X
            
            # Calculate depth difference (these two are equal, just choose depending on 
            # if using du would error due to vertical epipolar line)
            delta_depth = self.compute_discretization_step(depth, u, v, w, a, du, dv)
            rel_discretization_error = abs(delta_depth) / depth if depth > 0 else 0.0

            output.append((depth, u, v, X, rel_discretization_error))

            depth += delta_depth
            u += self.r * du
            v += self.r * dv
            w = depth * a[2] + b[2]

        return output