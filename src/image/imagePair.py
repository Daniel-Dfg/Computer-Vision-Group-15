from pydantic import BaseModel, Field, model_validator

"""
Only a data holder with simple validation (similar to the Camera class). 
"""
class ImagePair(BaseModel):
    ref_id: int = Field(ge=0)
    target_id: int = Field(ge=0)
    baseline_angle_deg: float = Field(ge=0, le=180)
    scale_ratio: float = Field(ge=0)

    @model_validator(mode="after")
    def references_validity(self):
        if self.ref_id == self.target_id:
            raise AttributeError("ref_id == target_id")
        return self