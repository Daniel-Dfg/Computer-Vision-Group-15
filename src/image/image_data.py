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
    camera: Camera
    calibration_points: PointCloud | None

    _image: npt.NDArray[np.uint8] | None

    def __init__(self, path: str, camera: Camera, calibration_points: PointCloud | None = None):
        super().__init__(path=path, camera=camera, calibration_points=calibration_points, _image=None)

    def camera_center(self) -> npt.NDArray[np.float64]:
        return self.camera.C

    @cached_property
    def image(self) -> NDArray[np.uint8]:
        return np.array(Image.open(self.path).convert("L"))

    @classmethod
    def from_epfl_dataset(cls, dataset: str, id: int, use_calibration_points: bool = True) -> "ImageData":
        """Extracts image data under the EPFL dataset formatting
        """
        path = f"./data/{dataset}/rdimage.{id:03}.ppm"

        builder = CameraBuilder()

        camera = builder.camera_from_ppm(path + ".camera")

        if use_calibration_points:
            calibration_points = PointCloud.from_ppm(path + ".3Dpoints")
        else:
            calibration_points = None

        return cls(path, camera, calibration_points)