from image.dataset import DatasetInfo

import numpy as np
import numpy.typing as npt

import os

# def read_ply(dataset: DatasetInfo, data_dir: str, downsample: int = 100) -> npt.NDArray[np.float64]:
def read_ply(ply_path: str, downsample: int = 1) -> npt.NDArray[np.float64]:
    # if dataset.ground_truth is None:
    #     raise ValueError("Tried to read ground truth of dataset with none")

    # ply_path = os.path.join(data_dir, dataset.ground_truth)

    points: list[list[float]] = []

    with open(ply_path, "r", encoding="utf-8") as f:
        vertex_count: int | None = None

        while vertex_count is None:
            line = f.readline()

            if line.startswith("element vertex"):
                vertex_count = int(line.split()[2])

        while not f.readline().startswith("end_header"): continue

        for line_i, line in enumerate(f):
            if line_i % downsample == 0:
                points.append([float(x) for x in line.split()[:3]])

        # for _ in range(0, vertex_count, downsample):
        #     line = f.

        #     points.append([float(x) for x in line.split()[:3]])

    return np.asarray(points, dtype=np.float64)

def read_ground_truth(dataset: DatasetInfo, data_dir: str, downsample: int = 100) -> npt.NDArray[np.float64]:
    if dataset.ground_truth is None:
        raise ValueError("Tried to read ground truth of dataset with none")

    ply_path = os.path.join(data_dir, dataset.root, dataset.ground_truth)

    return read_ply(ply_path, downsample)
