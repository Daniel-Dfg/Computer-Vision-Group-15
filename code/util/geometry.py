import numpy as np
import numpy.typing as npt

from typing import Any, TypeVar

# T = TypeVar("T", bound=np.generic[Any])

def normalize(v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Normalizes the given vector to unit length
    """
    return v / np.linalg.norm(v)

def angle_between(v1: npt.NDArray[np.float64], v2: npt.NDArray[np.float64]) -> np.float64:
    """Returns the angle in radians between two vectors
    """
    cosine = np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2)

    return np.arccos(np.clip(cosine, -1., 1.))
    # return np.arccos(cosine)

def angle_between_vectorized(v1: npt.NDArray[np.float64], v2: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Returns the angle in radians between two sets of vectors
    """
    v1_norm = np.linalg.norm(v1, axis=1)
    v2_norm = np.linalg.norm(v2, axis=1)

    dots = np.sum(v1 * v2, axis=1)

    cosines = dots / v1_norm / v2_norm

    return np.arccos(np.clip(cosines, -1., 1.))
