from functools import cached_property
from camera.camera import Camera
from point.point_cloud import PointCloud
from PIL import Image
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

class ImageData(BaseModel):
    path: str
    camera: Camera
    calibration_points: PointCloud | None = None

    @cached_property
    def image(self) -> NDArray[np.uint8]:
        return np.array(Image.open(self.path).convert("L"))

    def camera_center(self) -> NDArray[np.float64]:
        return self.camera.C
