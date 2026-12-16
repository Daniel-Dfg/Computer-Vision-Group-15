from image.dataset import DatasetInfo
from point.point_cloud import PointCloud

import numpy as np
import numpy.typing as npt

import os

# def read_ply(dataset: DatasetInfo, data_dir: str, downsample: int = 100) -> npt.NDArray[np.float64]:
def read_ply(ply_path: str, downsample: int = 1) -> PointCloud:
    points: list[list[float]] = []
    precision_scores: list[float] = []

    with open(ply_path, "r", encoding="utf-8") as f:
        vertex_count: int | None = None

        while vertex_count is None:
            line = f.readline()

            if line.startswith("element vertex"):
                vertex_count = int(line.split()[2])

        while not f.readline().startswith("end_header"): continue

        for line_i, line in enumerate(f):
            if line_i % downsample == 0:
                split = line.split()

                points.append([float(x) for x in split[:3]])

                if len(split) > 3:
                    precision_scores.append(float(split[3]))

    return PointCloud(
        points=np.asarray(points, dtype=np.float64),
        precision_scores=np.asarray(precision_scores, dtype=np.float64) if len(precision_scores) else None
    )

def read_ground_truth(dataset: DatasetInfo, data_dir: str, downsample: int = 100) -> npt.NDArray[np.float64]:
    if dataset.ground_truth is None:
        raise ValueError("Tried to read ground truth of dataset with none")

    ply_path = os.path.join(data_dir, dataset.root, dataset.ground_truth)

    return read_ply(ply_path, downsample).points
