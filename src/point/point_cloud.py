import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from custom_exceptions.exception import MalformedDataError
from camera.camera import Camera

"""
Creates a point could from a given set of file formats.
Currently, the only format supported is `ppm.3Dpoints`.
"""
class PointCloud(BaseModel):
    points: NDArray[np.float64]
    precision_scores: NDArray[np.float64] | None = None

    class Config:
        arbitrary_types_allowed = True

    @classmethod # use : p = PointCloud.from_ppm("file.ppm.3Dpoints")
    def from_ppm(cls, filepath: str):
        rows: list[list[float]] = []
        with open(filepath, "r", encoding="utf-8") as f:
            dims, quantity = (int(i) for i in f.readline().split())
            count = 0
            for line in f:
                count += 1
                parts = line.split()
                if len(parts) != dims:
                    raise MalformedDataError(str(parts), f"[{"float " * dims}] (len {dims})")
                rows.append([float(p) for p in parts])

        if len(rows) != quantity:
            print(f"WARN : point count in {filepath} which is {quantity} doesn't match the actual number of points created, which is {count}.")

        return cls(points=np.array(rows, dtype=np.float64).reshape(-1, dims))

    def compute_precision_scores(self, camera: Camera, baseline_angle_rad: float) -> NDArray[np.float64]:
        """Calculates and stores q(X) precision scores for all 3D points in the point cloud.
        """
        scores = camera.compute_precision_scores_batch(self.points, baseline_angle_rad)
        self.precision_scores = scores
        return scores