from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from custom_exceptions.exception import MalformedDataError
from camera.camera import Camera

try:
    import cpp_emvs as ce
except ImportError:
    ce = None  # type: ignore[assignment]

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

    def to_ply(self, filepath: str) -> None:
        """Saves the 3D point cloud to a standard ASCII PLY file.
        """
        n_points = len(self.points)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {n_points}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            if self.precision_scores is not None and len(self.precision_scores) == n_points:
                f.write("property float precision_score\n")
            f.write("end_header\n")
            for i in range(n_points):
                pt = self.points[i]
                if self.precision_scores is not None and len(self.precision_scores) == n_points:
                    f.write(f"{pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f} {self.precision_scores[i]:.6f}\n")
                else:
                    f.write(f"{pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f}\n")

    def to_XPointCloud(self) -> ce.XPointCloud:
        return ce.XPointCloud(self.points, self.precision_scores)

    @staticmethod
    def from_XPointCloud(xcloud: ce.XPointCloud) -> "PointCloud":
        return PointCloud(points=xcloud.points, precision_scores=xcloud.precision_scores)