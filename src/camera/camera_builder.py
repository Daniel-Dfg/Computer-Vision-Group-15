from pydantic import BaseModel

"""
Used to build Camera instances from "raw" data.
Will probably hold parsing + mathematical conversions towards a Camera's K, R and C matrices.
"""
class CameraBuilder(BaseModel):
    ...