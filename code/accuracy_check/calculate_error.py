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
    # 1 error value for each point
    errors = np.empty((point_cloud.points.shape[0], len(images)))

    for i, im in enumerate(images):
        cam = im.camera

        cam_points = cam.world_points_to_camera_space(point_cloud.points)

        depths = cam_points[:, 2]
        pixels = cam.project_camera_points(cam_points)

        truth_cam_points = cam.world_points_to_camera_space(ground_truth)

        truth_depths = truth_cam_points[:, 2]
        truth_pixels_kdtree = KDTree(cam.project_camera_points(truth_cam_points))

        distances, nearest = truth_pixels_kdtree.query(pixels, distance_upper_bound=kd_search_radius)
        has_match = np.isfinite(distances)
        matched_truth_depths = truth_depths[nearest[has_match]]

        # error = np.abs(depths[has_match] - matched_truth_depths) / matched_truth_depths
        error = np.abs(depths[has_match] - matched_truth_depths) / matched_truth_depths

        errors[has_match, i] = error

    return np.min(errors, axis=1)
