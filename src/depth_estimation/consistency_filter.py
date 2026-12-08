import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from scipy.spatial import KDTree

from camera.camera import Camera
from point.point_cloud import PointCloud
from image.image_data import ImageData
from image.image_pairer import ImagePairer


class ConsistencyFilter(BaseModel):
    """Multi-view consistency filter (eq. 3 and 4 of the paper)."""

    min_consistent_views: int = Field(ge=1, default=1) # The "C" of the paper : minimum number of confirming views (ideally, C > 2, per section 4.3 of the paper)
    tolerance_thresh: float = Field(gt=0, default=0.02)
    search_radius: float = Field(gt=0, default=4.0)
    max_neighbors: int = Field(ge=1, default=10)

    def _closest_images(self, image_id: int, candidates: list[int], images: list[ImageData], pairer: ImagePairer) -> list[int]:
        """
        Selects at most the `max_neighbors` closest cameras by relative scale ratio.
        """
        others = [other for other in candidates if other != image_id]
        others.sort(key=lambda other: abs(1. - pairer.compute_scale_ratio(images[image_id], images[other], pairer.MIN_DEPTH, pairer.MAX_DEPTH)))
        return others[:self.max_neighbors]

    def _is_confirmed_by(self, points: NDArray[np.float64], neighbor_cam: Camera,
                         found_pixels: KDTree, found_depths: NDArray[np.float64]):
        
        confirmed = np.zeros(len(points), dtype=bool)
        
        camera_points = neighbor_cam.world_points_to_camera_space(points)
        depths = camera_points[:, 2]
        in_front = np.flatnonzero(depths > 0)
        if len(in_front) == 0:
            return confirmed

        pixels = neighbor_cam.project_camera_points(camera_points[in_front])[:, :2]
        distances, nearest = found_pixels.query(pixels, distance_upper_bound=self.search_radius)

        has_sample = np.isfinite(distances)
        in_front_valid, nearest_valid = in_front[has_sample], nearest[has_sample]
        stored = found_depths[nearest_valid]

        # \eps_i,k(X) <= tolerance : eq. 3 of the paper
        confirmed[in_front_valid] = np.abs(depths[in_front_valid] - stored) / stored <= self.tolerance_thresh
        return confirmed

    def filter(self, clouds: dict[int, PointCloud], images: list[ImageData], pairer: ImagePairer) -> dict[int, PointCloud]:
        cameras = [img.camera for img in images]
        found: dict[int, tuple[KDTree, NDArray[np.float64]]] = {}
        for image_id, cloud in clouds.items():
            if len(cloud.points) > 0:
                camera_points = cameras[image_id].world_points_to_camera_space(cloud.points)
                pixels = cameras[image_id].project_camera_points(camera_points)[:, :2]
                found[image_id] = (KDTree(pixels), camera_points[:, 2])

        filtered: dict[int, PointCloud] = {}
        for image_id, cloud in clouds.items():
            votes = np.zeros(len(cloud.points), dtype=int)
            for other in self._closest_images(image_id, list(found), images, pairer):
                found_pixels, found_depths = found[other]
                votes += self._is_confirmed_by(cloud.points, cameras[other], found_pixels, found_depths)

            keep = votes >= self.min_consistent_views
            scores = None if cloud.precision_scores is None else cloud.precision_scores[keep]
            filtered[image_id] = PointCloud(points=cloud.points[keep], precision_scores=scores)

        return filtered