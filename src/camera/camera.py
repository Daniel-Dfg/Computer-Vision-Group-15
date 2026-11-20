from functools import cached_property
from typing import Any
from pydantic import model_validator, BaseModel, Field
import numpy as np
import numpy.typing as npt
from enum import StrEnum, IntEnum, auto
from numpy.typing import NDArray
from custom_exceptions.exception import MatrixDimensionsError, MatrixValuesError


# for testing
import cv2


"""
A class to check and hold a given camera's parameters : if its values
don't fall into valid bounds, an Exception is raised.
CamsParamsNames and CamParamsValues are helpers.
"""

class CamsParamsNames(StrEnum):
    param_name = auto()
    expected_dimensions = auto()
    lower_bounds = auto()
    upper_bounds = auto()

class CamsParamsValues():
    K : dict[CamsParamsNames, Any] = \
        {CamsParamsNames.param_name : "K",
         CamsParamsNames.expected_dimensions : (3,3),
         CamsParamsNames.lower_bounds : np.array([
        [     0, -np.inf,      0],  # fx >= 0, s = -inf, cx >= 0
        [     0,       0,      0],  # 0, fy >= 0, cy >= 0
        [     0,       0,      1]
        ]),
         CamsParamsNames.upper_bounds : np.array([
        [np.inf,  np.inf, np.inf],  # fx < inf, s = inf, cx < inf
        [     0,  np.inf, np.inf],  # 0, fy < inf, cy < inf
        [     0,       0,      1]
    ])}
    R : dict[CamsParamsNames, Any] = \
        {CamsParamsNames.param_name : "R",
         CamsParamsNames.expected_dimensions : (3,3),
         CamsParamsNames.lower_bounds : np.array([
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0]
        ]),
         CamsParamsNames.upper_bounds : np.array([
        [ 1.0,  1.0,  1.0],
        [ 1.0,  1.0,  1.0],
        [ 1.0,  1.0,  1.0]
    ])}
    t : dict[CamsParamsNames, Any] = \
        {CamsParamsNames.param_name : "t",
         CamsParamsNames.expected_dimensions : (3,1),
         CamsParamsNames.lower_bounds : np.array([
        [-np.inf],
        [-np.inf],
        [-np.inf]
        ]),
         CamsParamsNames.upper_bounds : np.array([
        [ np.inf],
        [ np.inf],
        [ np.inf]
    ])}

class Camera(BaseModel):
    id : int = Field(ge=0)
    K : NDArray[np.float64]
    R : NDArray[np.float64]
    t : NDArray[np.float64]
    distortion_coeffs : NDArray[np.float64] #TODO : add distorion coeffs parameters

    C : NDArray[np.float64]
    principal_point : NDArray[np.float64]
    focal_lengths : NDArray[np.float64]

    class Config:
        arbitrary_types_allowed = True

    # ---- Validation ---- #

    @model_validator(mode="after")
    def calibration_data_validity(self):

        for mat, params in zip((self.K,             self.R,             self.t),
                               (CamsParamsValues.K, CamsParamsValues.R, CamsParamsValues.t)):
            h, w = mat.shape
            if (h, w) != params[CamsParamsNames.expected_dimensions]:
                raise MatrixDimensionsError(params[CamsParamsNames.param_name], (h, w), params[CamsParamsNames.expected_dimensions])

            bounds = (mat >= params[CamsParamsNames.lower_bounds]) & (mat <= params[CamsParamsNames.upper_bounds])
            if not np.all(bounds):
                bad = np.argwhere(~bounds)
                raise MatrixValuesError(params[CamsParamsNames.param_name], mat, params[CamsParamsNames.lower_bounds], params[CamsParamsNames.upper_bounds], bad.tolist())
        return self

    # ---- Calculation ---- #

    class ExtFormat(IntEnum):
        CAM_TO_WORLD = auto()
        WORLD_TO_CAM = auto()

    def __init__(self, id: int, K: NDArray[np.float64], R: NDArray[np.float64], t: NDArray[np.float64], distortion_coeffs: NDArray[np.float64], ext_format: ExtFormat):
        c2w = ext_format == self.ExtFormat.CAM_TO_WORLD
        w2c_C = (-R.T @ t)  # The camera center if the data is WORLD_TO_CAM (this is t if the data is CAM_TO_WORLD)

        super().__init__(
            id = id, 
            K = K, R = (R.T if c2w else R), t = (w2c_C if c2w else t), 
            distortion_coeffs = distortion_coeffs,

            # Camera center in world coordinates
            C = (t if c2w else w2c_C),
            # Image center (in image coordinates, of course)
            principal_point = K[0:2, 2],
            focal_lengths = np.array([K[0, 0], K[1, 1]])
        )

        # Camera center in world coordinates
        # self.C = -R.T @ t
        # # Image center (in image coordinates, of course)
        # self.principal_point = K[0:2, 2]
        # self.focal_lengths = np.array([K[0, 0], K[1, 1]])

    # Made these cause I thought we'd need them, in the end didn't use them.
    # Keeping them for now just in case.
    def _to_normalized(self, image_point: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """2D image point -> Normalized point based on intrinsics
        """
        return (image_point - self.principal_point) / self.focal_lengths

    def _to_unnormalized(self, normalized_point: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Normalized point -> 2D image point based on intrinsics
        """
        return self.focal_lengths * normalized_point + self.principal_point

    def _radial_distortion_factor(self, normalized_point: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Calculates the radial distortion factor of a set of normalized 2D image points.

        This value depends on the distortion coefficients k1...kn, and the distance
        from the point to the principal point.
        """
        r2 = np.sum(np.square(normalized_point), axis=1)
        distortion_factor = np.ones_like(r2)

        for k in self.distortion_coeffs:
            distortion_factor += k * r2
            r2 = r2 * r2

        return distortion_factor

    def principal_ray_direction(self) -> npt.NDArray[np.float64]:
        """Calculates and returns the direction of the principal ray (ray from camera center to image center)
        """
        return self.R[2, :] # = R.T @ [0, 0, 1], third row of R
        
        # Reasoning:
        # - K is a transform from camera to image coordinates
        # - Therefore, the direction in camera coordinates through a point (u, v) is given by K^-1 @ [u, v, 1]
        # - The principal ray passes through (cx, cy)
        # - K^-1 @ [cx, cy, 1] = [0, 0, 1]
        # - Converting to world coordinates: R.T @ [0, 0, 1] (no need for translation as this is just direction)
    
    def fov(self, screen_width: int, screen_height: int) -> npt.NDArray[np.float64]:
        """Calculates the field-of-view in radians given the image dimensions
        """
        dims = np.array([screen_width, screen_height])

        return 2 * np.arctan(dims / 2. / self.focal_lengths)

    def project_camera_points(self, camera_points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        normalized = camera_points / camera_points[:, 2:]
        # print("normalized", normalized)

        radial_distortion_factor = self._radial_distortion_factor(normalized)[:, np.newaxis]
        tangential_distortion_factor = np.zeros_like(radial_distortion_factor)  # Unimplemented for now

        # print(radial_distortion_factor)
        distorted = normalized * radial_distortion_factor + tangential_distortion_factor

        # print("distorted", distorted)

        projected = (self.K @ distorted.T).T

        

        return projected
        # return projected * (-1., -1., 0.)

    def project_world_points(self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Projects a set of 3D world points onto the 2D image plane
        """
        camera_points = (self.R @ points.T + self.t).T

        # print(camera_points)

        return self.project_camera_points(camera_points)

    def get_visible_points(self, points: npt.NDArray[np.float64], screen_width: int, screen_height: int):
        """"""

        camera_points = (self.R @ points.T + self.t).T
        in_front_of_camera = camera_points[:, 2] > 0

        # print("cam:", camera_points)

        projections = self.project_camera_points(camera_points)

        # print("batch:", projections)
        
        # rvec, _ = cv2.Rodrigues(self.R)
        
        # dist = np.array([self.distortion_coeffs[0, 0], self.distortion_coeffs[1, 0], 0., 0., self.distortion_coeffs[2, 0]])

        # pts, _ = cv2.projectPoints(points, rvec, self.t, self.K, dist)

        # print("opencv:", pts)

        return np.all(np.logical_and(in_front_of_camera[:, np.newaxis], projections >= 0, projections <= (screen_width, screen_height, 1)), axis=1)

    def projected_sphere_radius(self, center_world: npt.NDArray[np.float64], radius_world: np.float64) -> np.float64:
        """Projects a 3D world-coordinate sphere onto the 2D image plane.

        Returns a rough estimate of the projected circle's radius, calculated by scaling the radius of the
        "visible circle" of the sphere from the camera.

        Note that the true perspective projection of a sphere would be an ellipse.
        """
        center_distance = np.linalg.norm(center_world - self.C)
        tangent_distance = np.sqrt(center_distance * center_distance - radius_world * radius_world)

        visible_circle_radius = radius_world / center_distance * tangent_distance

        # Distance from camera to visible circle radius plane
        depth = tangent_distance * visible_circle_radius / radius_world

        # TODO: maybe refine this a bit

        # Using fx is arbitrary here. It leads to a rougher estimate, but it doesn't really matter
        # since we're taking relative scales and *all* radii will be scaled by their camera's fx.
        return visible_circle_radius / depth * self.focal_lengths[0]

    def world_points_to_camera_space(self, world_points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return (self.R @ world_points.T + self.t).T

    def camera_points_to_world_space(self, camera_points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return (self.R.T @ (camera_points - self.t.T).T).T

    def project_spheres_at_points(self, world_points: npt.NDArray[np.float64], radius_world: np.float64):
        """Vectorized version of the above method.
        """
        camera_points = self.world_points_to_camera_space(world_points)

        # print(world_points)

        # tw = (self.R.T @ (world_points - self.t.T).T).T
        # print(self.t.T)
        # print("orig", world_points - self.t.T)

        # tw = (self.R.T @ (world_points - self.t.T).T).T
        # print("trans", tw)

        # print(self.R @ tw.T)

        # back = (self.R @ tw.T + self.t).T
        # print("back", back)

        # p = world_points[0]
        # print("orig", p)

        # trans = self.R.T @ (p - self.t.T).T
        # print("trans", trans.T)

        # back = self.R @ trans + self.t
        # print("back", back)


        center_distances = np.linalg.norm(camera_points, axis=1)
        # print(radius_world)
        tangent_distances = np.sqrt(center_distances * center_distances - radius_world * radius_world)

        # visible_circle_radii = radius_world / center_distances * tangent_distances

        # # Distance from camera to visible circle radius plane
        # depths = tangent_distances * visible_circle_radii / radius_world

        # depths = tangent_distances * tangent_distances / center_distances

        return radius_world / tangent_distances * self.focal_lengths[0]
    