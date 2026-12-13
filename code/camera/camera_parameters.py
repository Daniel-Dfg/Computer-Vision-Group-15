from enum import StrEnum, auto
from typing import Any
import numpy as np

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
        [     0, -np.inf,      0],  # fx >= 0, s = -inf, cx >= 0
        [     0,       0,      0],  # 0, fy >= 0, cy >= 0
        [     0,       0,      1]
        ]),
         CamsParamsNames.upper_bounds : np.array([
        [np.inf,  np.inf, np.inf],  # fx < inf, s = inf, cx < inf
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
