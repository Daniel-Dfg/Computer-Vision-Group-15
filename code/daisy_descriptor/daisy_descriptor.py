from __future__ import annotations
"""
This file will most likely contain a way to validate a proposed DAISY descriptor,
as the Camera class is a "validator" for proposed K, R, C matrices.
"""
try:
    from cpp_emvs import XDaisyParameters, XFastDaisySampler
except ImportError:
    XDaisyParameters = None  # type: ignore[assignment,misc]
    XFastDaisySampler = None  # type: ignore[assignment,misc]

from pydantic import BaseModel, Field
import numpy as np
import numpy.typing as npt
from scipy import ndimage

class DaisyParameters(BaseModel):
    """Parameters for the DAISY descriptor
    """
    R: float = Field(gt=0, default=8)   # Descriptor radius
    Q: int = Field(ge=1, default=2)     # Radius quantization
    T: int = Field(ge=1, default=4)     # Angle quantization
    H: int = Field(ge=1, default=4)     # Histogram bins (number of orientation maps)

    def scale(self, scale: float) -> "DaisyParameters":
        new_params = self.model_copy()
        new_params.R = new_params.R * scale

        return new_params

class DaisyDescriptor(BaseModel):
    R: float = Field(gt=0, default=8)   # Descriptor radius
    Q: int = Field(ge=1, default=2)     # Radius quantization
    T: int = Field(ge=1, default=4)     # Angle quantization
    H: int = Field(ge=1, default=4)     # Histogram bins (number of orientation maps)

    descriptor_size: int = Field(gt=0, default=8)

    def _calculate_grid_points(self) -> npt.NDArray[np.float64]:
        """Calculates sampling points relative to descriptor center
        """
        grid_points = np.zeros((self._grid_point_count, 2))

        for rq in range(self.Q):
            radius = (float(rq + 1) / self.Q) * self.R

            for tq in range(self.T):
                theta = (float(tq) / self.T) * 2*np.pi

                grid_points[rq * self.T + tq + 1][0] = radius * np.sin(theta)
                grid_points[rq * self.T + tq + 1][1] = radius * np.cos(theta)

        return grid_points

    def _calculate_orientation_maps(self) -> npt.NDArray[np.float64]:
        assert(self._image is not None)

        h, w = self._image.shape

        orientation_maps: npt.NDArray[np.float64] = np.empty((self.H, h, w))

        # Make sure our data types are signed... *cough* totally didn't make that mistake *cough*
        signed_image = self._image.astype(np.float64)

        # dx = ndimage.convolve1d(signed_image, [1, 0, -1], axis=1)
        # dy = ndimage.convolve1d(signed_image, [1, 0, -1], axis=0)
        dx = np.zeros_like(signed_image)
        dy = np.zeros_like(signed_image)
        dx[:, :-1] = np.diff(signed_image, n=1, axis=1)
        dy[:-1, :] = np.diff(signed_image, n=1, axis=0)

        for hq in range(self.H):
            theta = (float(hq) / self.H) * 2*np.pi

            g = np.cos(theta) * dx + np.sin(theta) * dy
            g[g < 0] = 0

            orientation_maps[hq, :, :] = g
        # magnitudes = np.sqrt(dx * dx + dy * dy)
        # orientations = np.arctan2(dy, dx)

        # k = self.H / np.pi

        # for hq in range(self.H):
        #     theta = (float(hq) / self.H) * 2*np.pi

        #     orientation_maps[hq, :, :] = np.exp(k * np.cos(orientations - theta))
        #     orientation_maps[hq, :, :] = orientation_maps[hq, :, :] * magnitudes

        return orientation_maps

    def _calculate_convolved_orientations(self):
        """Calculates all convolved orientation map layers
        """
        assert(self._image is not None)

        # t = time.time_ns()

        h, w = self._image.shape
        descriptor_size = int(np.ceil(self.R))

        # We pad the edges of the convolved orientations to account for offscreen sampling
        # This is mostly for the batch descriptor calculations
        convolved = np.empty((self.Q, self.H, h + descriptor_size*2, w + descriptor_size*2))

        sigmas = [(float(rq + 1) / float(2*self.Q)) * self.R for rq in range(self.Q)]

        last_blurred = ndimage.gaussian_filter(self._orientation_maps, (0, sigmas[0], sigmas[0]))
        convolved[0] = np.pad(last_blurred, ((0, 0), (descriptor_size, descriptor_size), (descriptor_size, descriptor_size)), constant_values=0)

        for rq in range(1, self.Q):
            sigma = np.sqrt(sigmas[rq] * sigmas[rq] - sigmas[rq-1] * sigmas[rq-1])
            # for hq in range(self.H):
            #     last_blurred = ndimage.gaussian_filter(self._orientation_maps[hq], sigmas[rq])
            # sigma = sigmas[rq]
            
            # last_blurred = ndimage.gaussian_filter(self._orientation_maps, (0, sigma, sigma))
            last_blurred = ndimage.gaussian_filter(last_blurred, (0, sigma, sigma))
                # convolved[rq, hq, :, :] = np.pad(last_blurred, ((descriptor_size, descriptor_size), (descriptor_size, descriptor_size)), constant_values=0)
            convolved[rq, :, :, :] = np.pad(last_blurred, ((0, 0), (descriptor_size, descriptor_size), (descriptor_size, descriptor_size)), constant_values=0)

        # t2 = time.time_ns()

        # print(f"Convolved orientations: {(t2-t)//1_000_000} ms")

        return convolved

    def __init__(self, params: DaisyParameters):
        super().__init__(R=params.R, Q=params.Q, T=params.T, H=params.H)

        # In format (y, x)
        self._grid_point_count = self.Q * self.T + 1
        self._grid_points = self._calculate_grid_points()

        self.descriptor_size = int(np.ceil(self.R))

        # Initialize rotation to 0 rad
        self.set_descriptor_rotation(0.)

        # 8-bit grayscale image
        self._image: npt.NDArray[np.uint8] | None = None

    def set_descriptor_rotation(self, angle: float) -> None:
        """Sets the orientation of the descriptor, i.e. rotates the sampling points by the given angle in radians.
        """
        self._oriented_grid_points = np.empty_like(self._grid_points, dtype=int)
        self._orientation_angle = float(angle)
        
        # True 2D rotation in (y, x) coordinates: det = +1
        rotation_matrix = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])

        for i in range(self._grid_point_count):
            point = np.round(rotation_matrix @ self._grid_points[i])

            self._oriented_grid_points[i] = point
        
    def _sample_rotated_hist(self, rq: int, gy: npt.NDArray | int, gx: npt.NDArray | int) -> npt.NDArray[np.float64]:
        """Samples orientation histograms at (gy, gx) and shifts/interpolates bins by `_orientation_angle`."""
        angle = getattr(self, "_orientation_angle", 0.0)
        bin_shift = (angle / (2.0 * np.pi) * self.H) % self.H
        b0 = int(np.floor(bin_shift)) % self.H
        frac = bin_shift - np.floor(bin_shift)

        idx0 = (np.arange(self.H) + b0) % self.H
        idx1 = (idx0 + 1) % self.H

        if np.ndim(gy) == 0:
            return (1.0 - frac) * self._convolved_orientations[rq, idx0, gy, gx] + frac * self._convolved_orientations[rq, idx1, gy, gx]
        # Vectorized: result shape (n_points, H)
        v0 = self._convolved_orientations[rq][:, gy, gx][idx0].T
        v1 = self._convolved_orientations[rq][:, gy, gx][idx1].T
        return (1.0 - frac) * v0 + frac * v1

    def get_descriptor_at_point(self, x: int, y: int) -> npt.NDArray[np.float64]:
        """Calculate descriptor at a given point, at the descriptor's current orientation.

        To change orientation, call `Daisy.set_descriptor_rotation(angle)` first.
        """
        assert(self._image is not None)

        descriptor = np.zeros((self._grid_point_count, self.H))

        offset = np.array([y + self.descriptor_size, x + self.descriptor_size])

        grid_y, grid_x = self._oriented_grid_points[0] + offset
        descriptor[0] = self._sample_rotated_hist(0, int(grid_y), int(grid_x))

        for rq in range(self.Q):
            for tq in range(self.T):
                grid_point_index = rq * self.T + tq + 1
                grid_y, grid_x = self._oriented_grid_points[grid_point_index] + offset

                descriptor[grid_point_index] = self._sample_rotated_hist(rq, int(grid_y), int(grid_x))

        descriptor = descriptor.flatten()

        # Normalize entire descriptor
        if (descriptor_sum := np.sum(descriptor)) == 0:
            return descriptor
        else:
            return descriptor / descriptor_sum

    def get_descriptors_at_points(self, points: npt.NDArray) -> npt.NDArray[np.float64]:
        """Calculates descriptors for every point in the given array.

        To change orientation, call `Daisy.set_descriptor_rotation(angle)` first.
        """
        assert(self._image is not None)

        n_points = points.shape[0]
        descriptors = np.zeros((n_points, self._grid_point_count, self.H))

        offset_points = points + self.descriptor_size

        grid_points = self._oriented_grid_points[0] + offset_points
        descriptors[:, 0] = self._sample_rotated_hist(0, grid_points[:, 0], grid_points[:, 1])

        for rq in range(self.Q):
            for tq in range(self.T):
                grid_point_index = rq * self.T + tq + 1
                # These are the points at which we get the descriptors
                grid_points = self._oriented_grid_points[grid_point_index] + offset_points

                descriptors[:, grid_point_index, :] = self._sample_rotated_hist(rq, grid_points[:, 0], grid_points[:, 1])

        descriptors = descriptors.reshape(n_points, -1)

        sums = np.sum(descriptors, axis=1, keepdims=True)
        return np.divide(descriptors, sums, out=np.zeros_like(descriptors), where=sums > 0)

    def calculate_all_descriptors(self, angle: float):
        """Calculate descriptors for the entire image at once, at a given angle.
        
        Not very useful as descriptor angle should be different for each point, but it's here just in case.
        """
        assert(self._image is not None)

        self.set_descriptor_rotation(angle)

        h, w = self._image.shape

        descriptors = np.zeros((self._grid_point_count, self.H, h, w))

        for rq in range(self.Q):
            for tq in range(self.T):
                grid_point_index = rq * self.T + tq + 1
                y, x = self._oriented_grid_points[grid_point_index]

                min_y = y + self.descriptor_size
                max_y = y - self.descriptor_size if y != self.descriptor_size else None
                min_x = x + self.descriptor_size
                max_x = x - self.descriptor_size if x != self.descriptor_size else None

                # H, y, x
                shifted = self._convolved_orientations[rq, :, min_y:max_y, min_x:max_x]

                # G, H, y, x
                descriptors[grid_point_index] =  shifted / np.sum(shifted)  # normalize entire descriptor

        # Axes are in reverse order, but that's easily fixed with a few axis moves
        return descriptors

    def set_image(self, image: npt.NDArray[np.uint8]) -> None:
        """"""
        self._image = image
    
        self._orientation_maps = self._calculate_orientation_maps()
        self._convolved_orientations = self._calculate_convolved_orientations()

    # ---- To C++ ---- #

    def to_XFastDaisySampler(self) -> XFastDaisySampler:
        return XFastDaisySampler(
            XDaisyParameters(self.R, self.Q, self.T, self.H),
            self._convolved_orientations
        )

# Testing

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    # import imageio
    from PIL import Image

    import cv2

    h = 8

    d = DaisyDescriptor(DaisyParameters(R=8, Q=2, T=4, H=h))

    im = np.array(Image.open("./data/rathaus/rdimage.002.ppm").convert("L"))
    d.set_image(im)
    desc = d.get_descriptors_at_points(np.array([
        [0, 0],
        [100, 0],
        [0, 100],
        [100, 100],
    ]))

    print(desc)

    # cv2.Feature2D.getDefaultName

    # print(im)

    m = d._convolved_orientations

    # print(m[1])
    

    # plt.imshow(d._orientation_maps[1], cmap="gray", vmin=0, vmax=255)
    _, axes = plt.subplots(2, h//2)
    axes = axes.flatten()
    for i in range(h):
        axes[i].imshow(d._convolved_orientations[1, i], cmap="gray", vmin=0, vmax=5)
        axes[i].title.set_text(f"orientation map {i}")

    plt.show()

    # print(im)
    
    # import matplotlib.pyplot as plt


    # d = Daisy(R=10, Q=10, T=6, H=1)

    # d.orient_grid_points(np.pi /6)
    # print(d._oriented_grid_points)

    # # print(d._grid_points)
    # xp = d._grid_points[:, 1]
    # yp = d._grid_points[:, 0]

    # plt.plot(xp, yp, "o")

    # xp = d._oriented_grid_points[:, :, 1]
    # yp = d._oriented_grid_points[:, :, 0]

    # plt.plot(xp, yp, "s")

    # ax = plt.gca()
    # ax.set_xlim((-15, 15))
    # ax.set_ylim((-15, 15))

    # plt.show()
