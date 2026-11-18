import numpy as np
import numpy.typing as npt

from typing import Any, TypeVar

T = TypeVar("T", bound=np.generic[Any])

def normalize(v: npt.NDArray[T]) -> npt.NDArray[T]:
    """Normalizes the given vector to unit length
    """
    return v / np.linalg.norm(v)

def angle_between(v1: npt.NDArray, v2: npt.NDArray) -> np.float64:
    """Returns the angle in radians between two vectors
    """
    cosine = np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2)

    return np.arccos(np.clip(cosine, -1., 1.))

def angle_between_vectorized(target: npt.NDArray, others: npt.NDArray) -> npt.NDArray[np.float64]:
    """Returns the angle in radians between two vectors
    """
    norms = np.linalg.norm(others, axis=1)
    target_norm = np.linalg.norm(target)

    dots = others @ target

    cosines = dots / norms / target_norm

    return np.arccos(np.clip(cosines, -1., 1.))

def radians_to_degrees(radians: np.float64) -> np.float64:
    return radians * 180. / np.pi
