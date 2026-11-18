from pydantic import BaseModel

from image.imageData import ImageData

from src.camera.camera import Camera
from src.image.imagePair import ImagePair

from util.geometry import angle_between, angle_between_vectorized, radians_to_degrees

import numpy as np

class ImagePairer(BaseModel):
    MIN_ANGLE_DEG: float = 10
    MAX_ANGLE_DEG: float = 30
    MIN_SCALE_RATIO: float = .8
    MAX_SCALE_RATIO: float = 1.2

    def is_valid_pair(self, pair : ImagePair) -> bool:
        ...

    def compute_baseline_angle(self, cam_ref: ImageData, cam_target: ImageData) -> float:
        """Calculates and returns the baseline angle between two images in degrees
        """
        baseline_angle: np.float64

        if cam_ref.calibration_points is not None and cam_target.calibration_points is not None:
            average_angles = []
            
            for cam in cam_ref, cam_target:
                rays_to_points = cam.calibration_points.points - cam.camera.C # type: ignore

                angles = angle_between_vectorized(cam.camera.principal_ray_direction(), rays_to_points)

                average_angles.append(np.sum(angles) / angles.size)

            baseline_angle = abs(average_angles[0] - average_angles[1])
        else:
            ref_direction = cam_ref.camera.principal_ray_direction()
            target_direction = cam_target.camera.principal_ray_direction()

            baseline_angle = angle_between(ref_direction, target_direction)

        return radians_to_degrees(baseline_angle)

    def compute_scale_ratio(self, 
                            cam_ref: ImageData, cam_target: ImageData, 
                            min_depth: np.float64, max_depth: np.float64) -> float:
        """
        """
        if cam_ref.calibration_points is not None and cam_target.calibration_points is not None:
            # Project spheres at calibration points
            ...
        else:
            # Project spheres at depth center (i.e. center = [x, y, mean_depth], varying x and y)
            mean_depth = (min_depth + max_depth) / 2.



        return 0.

    def pair(self, cameras: list[Camera]) -> list[ImagePair]:
        ...