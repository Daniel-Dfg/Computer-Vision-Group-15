from camera.camera_builder import CameraBuilder
from camera.camera import Camera

from point.point_cloud import PointCloud

from PIL import Image

import numpy as np
import numpy.typing as npt

from pydantic import BaseModel

class ImageData(BaseModel):
    path: str
    camera: Camera
    calibration_points: PointCloud | None

    _image: npt.NDArray[np.uint8] | None

    def __init__(self, path: str, camera: Camera, calibration_points: PointCloud | None):
        super().__init__(path=path, camera=camera, calibration_points=calibration_points, _image=None)

    def camera_center(self) -> npt.NDArray[np.float64]:
        return self.camera.C

    def get_image(self) -> npt.NDArray[np.uint8]:
        """Loads the image to memory if not yet done, then returns it.

        We only load the image when needed to save memory.
        """
        if self._image is None:
            self._image = np.array(Image.open(self.path).convert("L"))

        return self._image