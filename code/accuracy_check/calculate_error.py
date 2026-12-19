from image.image_data import ImageData
from point.point_cloud import PointCloud

from scipy.spatial import KDTree

import numpy as np
import numpy.typing as npt


def calculate_error(images: list[ImageData],
                    point_cloud: PointCloud, ground_truth: npt.NDArray[np.float64],
                    kd_search_radius: float = 4.) -> npt.NDArray[np.float64]:
    """
    """
    # 1 error value for each point; initialize to +inf so unmatched views don't hold garbage memory
    errors = np.full((point_cloud.points.shape[0], len(images)), np.inf, dtype=np.float64)

    for i, im in enumerate(images):
        cam = im.camera

        cam_points = cam.world_points_to_camera_space(point_cloud.points)
        depths = cam_points[:, 2]
        in_front = depths > 0
        if not np.any(in_front):
            continue

        pixels = cam.project_camera_points(cam_points[in_front])[:, :2]

        truth_cam_points = cam.world_points_to_camera_space(ground_truth)
        truth_depths = truth_cam_points[:, 2]
        truth_in_front = truth_depths > 0
        if not np.any(truth_in_front):
            continue

        truth_depths = truth_depths[truth_in_front]
        truth_pixels_kdtree = KDTree(cam.project_camera_points(truth_cam_points[truth_in_front])[:, :2])

        distances, nearest = truth_pixels_kdtree.query(pixels, distance_upper_bound=kd_search_radius)
        has_match = np.isfinite(distances)
        matched_truth_depths = truth_depths[nearest[has_match]]

        in_front_idx = np.flatnonzero(in_front)[has_match]
        error = np.abs(depths[in_front_idx] - matched_truth_depths) / matched_truth_depths

        errors[in_front_idx, i] = error

    return np.min(errors, axis=1)
