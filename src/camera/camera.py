from typing import Any
from pydantic import model_validator, BaseModel, Field
import numpy as np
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
    C : dict[CamsParamsNames, Any] = \
        {CamsParamsNames.param_name : "C",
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
    C : NDArray[np.float64]
    distortion_coeffs : NDArray[np.float64] #TODO : add distorion coeffs parameters

    @model_validator(mode="after")
    def calibration_data_validity(self):

        for mat, params in zip((self.K,             self.R,             self.C),
                               (CamsParamsValues.K, CamsParamsValues.R, CamsParamsValues.C)):
            h, w = mat.shape
            if (h, w) != params[CamsParamsNames.expected_dimensions]:
                raise MatrixDimensionsError(params[CamsParamsNames.param_name], (h, w), params[CamsParamsNames.expected_dimensions])

            bounds = (mat >= params[CamsParamsNames.lower_bounds]) & (mat <= params[CamsParamsNames.upper_bounds])
            if not np.all(bounds):
                bad = np.argwhere(~bounds)
                raise MatrixValuesError(params[CamsParamsNames.param_name], mat, params[CamsParamsNames.lower_bounds], params[CamsParamsNames.upper_bounds], bad.tolist())
        return self
