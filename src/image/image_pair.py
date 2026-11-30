from pydantic import BaseModel, Field, model_validator
import numpy as np

"""
Only a data holder with simple validation (similar to the Camera class). 
"""
class ImagePair(BaseModel):
    ref_id: int = Field(ge=0)
    target_id: int = Field(ge=0)
    baseline_angle_deg: float = Field(ge=0, le=180)
    scale_ratio: float = Field(ge=0)
    discretization_threshold: float = Field(ge=0, default=0.0)

    @property
    def baseline_angle_rad(self) -> float:
        """Baseline angle theta in radians."""
        return float(np.deg2rad(self.baseline_angle_deg))

    @model_validator(mode="after")
    def references_validity(self):
        if self.ref_id == self.target_id:
            raise AttributeError("ref_id == target_id")
        return self