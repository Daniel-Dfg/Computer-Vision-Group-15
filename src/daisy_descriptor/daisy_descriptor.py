"""
This file will most likely contain a way to validate a proposed DAISY descriptor,
as the Camera class is a "validator" for proposed K, R, C matrices.
"""
from pydantic import BaseModel

class DaisyDescriptor(BaseModel):
    ...