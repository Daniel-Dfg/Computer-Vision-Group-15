from camera.camera import Camera
from camera.camera_builder import CameraBuilder

from point.point_cloud import PointCloud

from PIL import Image

import numpy as np
import numpy.typing as npt

from functools import cached_property
from numpy.typing import NDArray
from pydantic import BaseModel

class ImageData(BaseModel):
    path: str

    image_width: int
    image_height: int

    camera: Camera
    calibration_points: PointCloud | None

    _image: npt.NDArray[np.uint8] | None

    def __init__(self, 
                 path: str, 
                 image_width: int, image_height: int, 
                 camera: Camera, 
                 calibration_points: PointCloud | None = None):
        super().__init__(
            path=path, 
            image_width=image_width, image_height=image_height,
            camera=camera, 
            calibration_points=calibration_points, 
            _image=None
        )

    def camera_center(self) -> npt.NDArray[np.float64]:
        return self.camera.C

    @cached_property
    def image(self) -> NDArray[np.uint8]:
        return np.array(Image.open(self.path).convert("L"))

    def get_visible_points(self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.bool]:
        """Gets points that are visible on the camera given the image's size
        """
        return self.camera.get_visible_points(points, self.image_width, self.image_height)
