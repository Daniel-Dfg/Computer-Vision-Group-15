from typing import Any
from pydantic import model_validator, BaseModel, Field
import numpy as np
import numpy.typing as npt
import enum
from enum import StrEnum, auto
from numpy.typing import NDArray
from src.custom_exceptions.exception import MatrixDimensionsError, MatrixValuesError

"""
A class to check and hold a given camera's parameters : if its values
don't fall into valid bounds, an Exception is raised.
CamsParamsNames and CamParamsValues are helpers.
"""

class CamsParamsNames(StrEnum):
    param_name = auto()
    expected_dimensions = auto()
    lower_bounds = auto()
    upper_bounds = auto()

class CamsParamsValues():
    K : dict[CamsParamsNames, Any] = \
        {CamsParamsNames.param_name : "K",
         CamsParamsNames.expected_dimensions : (3,3),
         CamsParamsNames.lower_bounds : np.array([
        [     0,       0,      0],  # fx >= 0, s = 0, cx >= 0
        [     0,       0,      0],  # 0, fy >= 0, cy >= 0
        [     0,       0,      1]
        ]),
         CamsParamsNames.upper_bounds : np.array([
        [np.inf,       0, np.inf],  # fx < inf, s = 0, cx < inf
        [     0,  np.inf, np.inf],  # 0, fy < inf, cy < inf
        [     0,       0,      1]
    ])}
    R : dict[CamsParamsNames, Any] = \
        {CamsParamsNames.param_name : "R",
         CamsParamsNames.expected_dimensions : (3,3),
         CamsParamsNames.lower_bounds : np.array([
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0]
        ]),
         CamsParamsNames.upper_bounds : np.array([
        [ 1.0,  1.0,  1.0],
        [ 1.0,  1.0,  1.0],
        [ 1.0,  1.0,  1.0]
    ])}
    t : dict[CamsParamsNames, Any] = \
        {CamsParamsNames.param_name : "t",
         CamsParamsNames.expected_dimensions : (3,1),
         CamsParamsNames.lower_bounds : np.array([
        [-np.inf],
        [-np.inf],
        [-np.inf]
        ]),
         CamsParamsNames.upper_bounds : np.array([
        [ np.inf],
        [ np.inf],
        [ np.inf]
    ])}



class Camera(BaseModel):
    id : int = Field(ge=0)
    K : NDArray[np.float64]
    R : NDArray[np.float64]
    t : NDArray[np.float64]
    distortion_coeffs : NDArray[np.float64] #TODO : add distorion coeffs parameters

    # ---- Validation ---- #

    @model_validator(mode="after")
    def calibration_data_validity(self):

        for mat, params in zip((self.K,             self.R,             self.t),
                               (CamsParamsValues.K, CamsParamsValues.R, CamsParamsValues.t)):
            h, w = mat.shape
            if (h, w) != params[CamsParamsNames.expected_dimensions]:
                raise MatrixDimensionsError(params[CamsParamsNames.param_name], (h, w), params[CamsParamsNames.expected_dimensions])

            bounds = (mat >= params[CamsParamsNames.lower_bounds]) & (mat <= params[CamsParamsNames.upper_bounds])
            if not np.all(bounds):
                bad = np.argwhere(~bounds)
                raise MatrixValuesError(params[CamsParamsNames.param_name], mat, params[CamsParamsNames.lower_bounds], params[CamsParamsNames.upper_bounds], bad.tolist())
        return self

    # ---- Calculation ---- #

    def __init__(self, id: int, K: NDArray[np.float64], R: NDArray[np.float64], t: NDArray[np.float64], distortion_coeffs: NDArray[np.float64]):
        super().__init__(id=id, K=K, R=R, t=t, distortion_coeffs=distortion_coeffs)

        # Calculate camera center
        self.C = -R.T @ t
        # Image center
        self.principal_point = K[0:2, 2]

    def principal_ray_direction(self) -> npt.NDArray[np.float64]:
        """Calculates and returns the direction of the principal ray (ray from camera center to image center)
        """
        return self.R[3] # = R.T @ [0, 0, 1], third row of R
        
        # Note that this can be verified:
        # - K is a transform from camera to image coordinates
        # - Therefore, the direction in camera coordinates through a point (u, v) is given by K^-1 @ [u, v, 1]
        # - The principal ray passes through (cx, cy)
        # - K^-1 @ [cx, cy, 1] = [0, 0, 1]
    
    def project_world_point(self, point: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Projects a 3D world point onto the 2D image plane
        """
        homogenous = self.K @ (self.R @ point + self.t)

        return homogenous[:2] / homogenous[2]

    def projected_sphere_axis(self, world_center: npt.NDArray[np.float64], world_radius: np.float64) -> np.float64:
        """Projects a 3D world-coordinate sphere onto the 2D image plane.

        Returns the major axis of the projected ellipse.
        """
        # camera_center = self.R @ world_center + self.t

        ...
