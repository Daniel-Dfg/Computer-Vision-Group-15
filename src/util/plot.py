import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D

import numpy as np
import numpy.typing as npt

# This is all for debugging

def plot_points(points: npt.NDArray[np.float64], ax: Axes3D, **params):
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], **params)