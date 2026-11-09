from pydantic import BaseModel

from src.camera.camera import Camera
from src.image.imagePair import ImagePair


class ImagePairer(BaseModel):
    MIN_ANGLE_DEG: float = 10
    MAX_ANGLE_DEG: float = 30
    MIN_SCALE_RATIO: float = .8
    MAX_SCALE_RATIO: float = 1.2

    def is_valid_pair(self, pair : ImagePair) -> bool:
        ...

    def compute_baseline_angle(self, cam_ref: Camera, cam_target:Camera) -> float:
        ...

    def compute_scale_ratio(self, cam_ref: Camera, cam_target:Camera) -> float:
        ...

    def pair(self, cameras: list[Camera]) -> list[ImagePair]:
        ...