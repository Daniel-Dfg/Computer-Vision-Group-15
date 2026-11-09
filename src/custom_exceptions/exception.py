import numpy as np
class MatrixDimensionsException(Exception):
    def __init__(self, matrix_name : str, matrix_dimensions : tuple, expected_dimensions : tuple[int]):
        super().__init__(f"Matrix {matrix_name} : expected the dimensions {expected_dimensions}, got {matrix_dimensions}")


class MatrixValuesException(Exception):
    def __init__(self, matrix_name : str, matrix_values : np.ndarray, lower_bounds : np.ndarray, upper_bounds : np.ndarray, violations : list):
        super().__init__(f"Matrix {matrix_name} : not all values respect theoretical lower and upper bounds.\n"
                         f"Current values : {[row for row in matrix_values]}\n"
                         f"Lower bounds : {[row for row in lower_bounds]}\n"
                         f"Upper bounds : {[row for row in upper_bounds]}\n"
                         f"Violations : {violations}")