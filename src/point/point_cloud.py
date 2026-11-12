import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from src.custom_exceptions.exception import MalformedDataError

"""
Creates a point could from a ppm.3Dpoints file.
Rough implementation : will have to be made more robust to adapt to
malformed data and other dataset formats.
"""
class PointCloud(BaseModel):
    points : NDArray[np.float64]

    def from_ppm(self, filepath : str):
        def to_floats(l : list):
            return np.array([float(j) for j in l])
        with open(filepath, "r", encoding="utf-8") as f:
            count = 0
            dims, quantity = [int(i) for i in f.readline().strip().split()]
            line = f.readline()
            while count != quantity and line:
                split_ver = line.strip().split()
                if len(split_ver) != dims:
                    raise MalformedDataError(str(split_ver), "[float, float, float] (len 3)")
                self.points += to_floats(split_ver)
                count += 1
        if count != quantity:
            print(f"WARN : point count in {filepath} which is {quantity} doesn't match the actual number of points created, which is {count}.")


