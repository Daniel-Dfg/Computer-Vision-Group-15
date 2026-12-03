import numpy as np
from pydantic import BaseModel, Field
from point.point_cloud import PointCloud


class VoxelGridFilter(BaseModel):
    """Merges multiple clouds into one, in which each cube of side
    `voxel_size` only keeps the point with the highest precision q(X).
    """

    voxel_size: float = Field(gt=0, default=0.05)

    def filter(self, clouds: list[PointCloud]) -> PointCloud:
        """All the points of the given clouds, restricted to the most precise one of each voxel.
        Every cloud needs precision scores (see PointCloud.compute_precision_scores).
        """
        all_points = []
        all_scores = []
        for cloud in clouds:
            all_points.append(cloud.points)
            all_scores.append(cloud.precision_scores)

        points = np.concatenate(all_points)
        scores = np.concatenate(all_scores)

        # Go through the points from the most to the least precise
        best_first = np.argsort(-scores, kind="stable")

        voxels = np.floor(points[best_first] / self.voxel_size)

        # np.unique tells where each voxel appears for the first time. The points are sorted by precision,
        # so this first point is the most precise one of its voxel.
        _, first_in_voxel = np.unique(voxels, axis=0, return_index=True)
        kept = best_first[first_in_voxel]

        return PointCloud(points=points[kept], precision_scores=scores[kept])