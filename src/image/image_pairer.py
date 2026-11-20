from pydantic import BaseModel

from image.image_data import ImageData

from camera.camera import Camera
from image.image_pair import ImagePair

from util.geometry import angle_between, angle_between_vectorized, normalize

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

    # ---- Helpers ---- #

    def _get_common_visible_points(self, cam1: Camera, cam2: Camera, points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            """Filters the given set of 3D world points, keeping only those that are visible
            from both given cameras
            """
            cam1_visible = cam1.get_visible_points(points, self.SCREEN_WIDTH, self.SCREEN_HEIGHT)
            cam2_visible = cam2.get_visible_points(points, self.SCREEN_WIDTH, self.SCREEN_HEIGHT)

            print(np.logical_and(cam1_visible, cam2_visible))

            return points[np.logical_and(cam1_visible, cam2_visible)]

    def _get_common_visible_calibration_points(self, cam_ref: ImageData, cam_target: ImageData) -> npt.NDArray[np.float64]:
        """Gets all calibration points of both images that are visible from both associated cameras
        """
        if cam_ref.calibration_points is None or cam_target.calibration_points is None:
            raise ValueError("Tried to get common visible calibration points from image with none")

        ref_points = cam_ref.camera.camera_points_to_world_space(cam_ref.calibration_points.points)
        target_points = cam_target.camera.camera_points_to_world_space(cam_target.calibration_points.points)

        calib_points = np.concat((ref_points, target_points))

        return self._get_common_visible_points(cam_ref.camera, cam_target.camera, calib_points)

    # ---- Pairing ---- #

    def compute_baseline_angle(self, cam_ref: ImageData, cam_target: ImageData) -> float:
        """Calculates and returns the baseline angle between two images in degrees
        """
        baseline_angle: np.float64

        if cam_ref.calibration_points is not None and cam_target.calibration_points is not None:
            visible_points = self._get_common_visible_calibration_points(cam_ref, cam_target)

            to_ref = cam_ref.camera_center().T - visible_points
            to_target = cam_target.camera_center().T - visible_points

            # Get all angles formed by ref_center->calib_point->target_center
            angles = angle_between_vectorized(to_ref, to_target)

            # Average them out
            baseline_angle = np.sum(angles) / angles.size
        else:
            ref_direction = cam_ref.camera.principal_ray_direction()
            target_direction = cam_target.camera.principal_ray_direction()

            baseline_angle = angle_between(ref_direction, target_direction)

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
            # Place spheres in front of first camera, then make sure second camera can see them
            mean_depth = (min_depth + max_depth) / 2.
            offset = radius * 2.

            # ref_space_spheres = np.array([
            #     [0., 0., mean_depth],
            #     [-offset, 0., mean_depth], [offset, 0., mean_depth],
            #     [0., -offset, mean_depth], [0., offset, mean_depth],
            # ])

            mid1 = ((cam_ref.camera_center() + cam_target.camera_center()) / 2.).flatten()
            mid2 = mid1 + (cam_ref.camera.principal_ray_direction() + cam_target.camera.principal_ray_direction()) / 2.

            mid_sphere = mid1 + normalize(mid2 - mid1) * mean_depth

            # print(mid_ray)

            world_spheres = np.array([
                mid_sphere,
                mid_sphere + (-offset, 0., 0.), mid_sphere + (offset, 0., 0.),
                mid_sphere + (0., -offset, 0.), mid_sphere + (0., offset, 0.)
            ])

            # world_spheres = cam_ref.camera.camera_points_to_world_space(ref_space_spheres)
            # print(cam_target.camera.principal_ray_direction())
            visible_spheres = self._get_common_visible_points(cam_ref.camera, cam_target.camera, world_spheres)

            if len(visible_spheres) == 0:
                # idk what to call this error, so
                raise RuntimeError("Error in scale ratio sphere placement")
                # return -1.

            # print(cam_ref.camera.get_visible_points(world_spheres, self.SCREEN_WIDTH, self.SCREEN_HEIGHT))
            # print(world_spheres)
            # print(cam_ref.camera.get_visible_points(world_spheres, self.SCREEN_WIDTH, self.SCREEN_HEIGHT))

            ref_radii = cam_ref.camera.project_spheres_at_points(visible_spheres, radius)
            target_radii = cam_target.camera.project_spheres_at_points(visible_spheres, radius)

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
        paired_flags = [-1 for _ in range(len(images))]

        for i, im in enumerate(images):
            # if paired_flags[i] > -1: continue

            best_image = -1

            best_angle = 0.
            best_scale = -1.
            min_scale_distance = float("inf")

            print(f"Pairing image {i}")

            for j in range(len(images)):
                if i == j: continue
                print(f"Try: image {j}")
                
                baseline_angle = self.compute_baseline_angle(im, images[j])
                print("Baseline:", baseline_angle)
                scale_ratio = self.compute_scale_ratio(im, images[j], self.MIN_DEPTH, self.MAX_DEPTH)

                # print("Baseline angle:", baseline_angle)
                # print("Scale ratio:", scale_ratio)
                
                if self._is_valid(baseline_angle, scale_ratio):
                # if True:
                    scale_distance = abs(1. - scale_ratio)

                    if scale_distance < min_scale_distance:
                        best_image = j

                        best_angle = baseline_angle
                        best_scale = scale_ratio
                        min_scale_distance = scale_distance
                    
            # if best_image == -1: raise RuntimeError("Could not match image")
            if best_image == -1: 
                print(f"Unpaired: {i}")
                continue

            pairs.append(ImagePair(
                ref_id=i,
                target_id=best_image,
                baseline_angle_deg=best_angle,
                scale_ratio=best_scale
            ))

            paired_flags[i] = best_image
            # paired_flags[best_image] = i

            print(paired_flags)

        return pairs