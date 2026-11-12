from pydantic import BaseModel
import numpy as np
from src.camera.camera import Camera

"""
Used to build Camera instances from "raw" data.
Will probably hold parsing + mathematical conversions towards a Camera's K, R and C matrices.
"""
class CameraBuilder:
    def __init__(self) -> None:
        self.current_id: int = 0

    def camera_from_ppm(self, filepath: str) -> Camera:
        with open(filepath, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        data = [np.array([float(val) for val in line.split()], dtype=np.float64) for line in lines]

        K = np.vstack(data[0:3])
        distortion_coeffs = data[3].reshape(3, 1)
        R = np.vstack(data[4:7])
        C = data[7].reshape(3, 1)

        self.current_id += 1

        return Camera(
            id=self.current_id,
            K=K,
            R=R,
            C=C,
            distortion_coeffs=distortion_coeffs
        )


