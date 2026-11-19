from pydantic import BaseModel

from image.image_data import ImageData

from camera.camera import Camera
from image.image_pair import ImagePair

from util.geometry import angle_between, angle_between_vectorized

import numpy as np
import numpy.typing as npt

class ImagePairer(BaseModel):
    # Minimum and maximum baseline angles between matchable cameras
    MIN_ANGLE_DEG: float = 10
    MAX_ANGLE_DEG: float = 30
    # Minimum and maximum scale ratios between matchable cameras
    MIN_SCALE_RATIO: float = .8
    MAX_SCALE_RATIO: float = 1.2
    # Depth range of the dataset
    MIN_DEPTH: float = 0.5
    MAX_DEPTH: float = 25.
    # Image size
    SCREEN_WIDTH: int
    SCREEN_HEIGHT: int

    def is_valid_pair(self, pair : ImagePair) -> bool:
        ...

    def _get_common_visible_calibration_points(self, cam_ref: ImageData, cam_target: ImageData) -> npt.NDArray[np.float64]:
        if cam_ref.calibration_points is None or cam_target.calibration_points is None:
            raise ValueError("Tried to get common visible calibration points from image with none")

        ref_points = cam_ref.camera.camera_points_to_world_space(cam_ref.calibration_points.points)
        target_points = cam_target.camera.camera_points_to_world_space(cam_target.calibration_points.points)

        calib_points = np.concat((ref_points, target_points))

        ref_visible = cam_ref.camera.get_visible_points(calib_points, self.SCREEN_WIDTH, self.SCREEN_HEIGHT)
        target_visible = cam_target.camera.get_visible_points(calib_points, self.SCREEN_WIDTH, self.SCREEN_HEIGHT)

        total_visible = np.logical_and(ref_visible, target_visible)
        
        return calib_points[total_visible]

    def compute_baseline_angle(self, cam_ref: ImageData, cam_target: ImageData) -> float:
        """Calculates and returns the baseline angle between two images in degrees
        """
        baseline_angle: np.float64

        if cam_ref.calibration_points is not None and cam_target.calibration_points is not None:
            visible_points = self._get_common_visible_calibration_points(cam_ref, cam_target)

            to_ref = cam_ref.camera_center().T - visible_points
            to_target = cam_target.camera_center().T - visible_points

            # print(to_ref)

            angles = angle_between_vectorized(to_ref, to_target)


            
            # for cam in cam_ref, cam_target:
            #     is_visible = cam.camera.get_visible_points(calib_points, self.SCREEN_WIDTH, self.SCREEN_HEIGHT) # type: ignore
            #     points = cam.calibration_points.points[is_visible] # type: ignore
            #     # points = cam.calibration_points.points # type: ignore

            #     # z_ray = np.array([0., 0., 1.])
            #     rays_to_points = points - cam.camera_center().T

            #     # print(rays_to_points.shape)

            #     angles = angle_between_vectorized(cam.camera.principal_ray_direction(), rays_to_points)
            #     # angles = angle_between_vectorized(z_ray, cam.calibration_points.points) # type: ignore

            #     # print(angles)

            #     average_angles.append(angles)

            # print(average_angles)

            # print(angles)

            baseline_angle = np.sum(angles) / angles.size
        else:
            ref_direction = cam_ref.camera.principal_ray_direction()
            target_direction = cam_target.camera.principal_ray_direction()

            baseline_angle = angle_between(ref_direction, target_direction)

            print(ref_direction, target_direction)

        return np.rad2deg(baseline_angle)

    def compute_scale_ratio(self, 
                            cam_ref: ImageData, cam_target: ImageData, 
                            min_depth: float, max_depth: float) -> float:
        """
        """
        ref_radii: npt.NDArray[np.float64]
        target_radii: npt.NDArray[np.float64]

        radius = np.float64((max_depth - min_depth) / 10.)  # Arbitrary, can be changed later

        if cam_ref.calibration_points is not None and cam_target.calibration_points is not None:
            visible_points = self._get_common_visible_calibration_points(cam_ref, cam_target)

            # Project spheres at calibration points
            ref_radii = cam_ref.camera.project_spheres_at_points(visible_points, radius)
            target_radii = cam_target.camera.project_spheres_at_points(visible_points, radius)
        else:
            # Project spheres at depth center (i.e. center = [x, y, mean_depth], varying x and y)
            mean_depth = (min_depth + max_depth) / 2.
            offset = radius * 2.

            spheres = np.array([
                [0., 0., mean_depth],
                [-offset, 0., mean_depth], [offset, 0., mean_depth],
                [0., -offset, mean_depth], [0., offset, mean_depth],
            ])

            # print(spheres)

            ref_radii = cam_ref.camera.project_spheres_at_points(spheres, radius)
            target_radii = cam_target.camera.project_spheres_at_points(spheres, radius)

        ref_avg_radius = np.sum(ref_radii) / ref_radii.size
        target_avg_radius = np.sum(target_radii) / target_radii.size

        return ref_avg_radius / target_avg_radius

    def _is_valid(self, baseline_angle: float, scale_ratio: float) -> bool:
        """Returns true if the given baseline angle and scale ratio are valid for a matchable camera pair
        """
        valid_baseline = baseline_angle >= self.MIN_ANGLE_DEG and baseline_angle <= self.MAX_ANGLE_DEG
        valid_scale = scale_ratio >= self.MIN_SCALE_RATIO and scale_ratio <= self.MAX_SCALE_RATIO

        return valid_baseline and valid_scale

    def pair(self, images: list[ImageData]) -> list[ImagePair]:
        pairs: list[ImagePair] = []

        for i, im in enumerate(images):
            best_image = -1

            best_angle = 0.
            best_scale = -1.
            min_scale_distance = float("inf")

            for j in range(i+1, len(images)):
                baseline_angle = self.compute_baseline_angle(im, images[j])
                scale_ratio = self.compute_scale_ratio(im, images[j], self.MIN_DEPTH, self.MAX_DEPTH)
                
                if self._is_valid(baseline_angle, scale_ratio):
                    scale_distance = abs(1. - scale_ratio)

                    if scale_distance < min_scale_distance:
                        best_image = j

                        best_angle = baseline_angle
                        best_scale = scale_ratio
                        min_scale_distance = scale_distance
                    
            if best_image == -1: raise RuntimeError("Could not match camera")

            pairs.append(ImagePair(
                ref_id=i,
                target_id=best_image,
                baseline_angle_deg=best_angle,
                scale_ratio=best_scale
            ))

        return pairs