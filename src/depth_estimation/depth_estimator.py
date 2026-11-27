from dataclasses import dataclass

from daisy_descriptor.daisy_descriptor import DaisyDescriptor, DaisyParameters
from depth_estimation.non_uniform_space_sampler import NonUniformSpaceSampler, sample_single
from image.image_data import ImageData
from image.image_pair import ImagePair

from pydantic import BaseModel, Field

import numpy as np
import numpy.typing as npt


class DepthEstimator(BaseModel):
    """Class that performs depth estimation for every pixel in a reference image, given a target image
    """
    ref_image: ImageData
    target_image: ImageData

    baseline_angle_deg: float = Field(ge=0, le=180)
    scale_ratio: float = Field(ge=0)

    # min and max depth for full depth probability distribution (i.e. not smoothed via neighbors)
    full_min_depth: float
    full_max_depth: float

    # Distribution smoothness
    sigma: float
    # Lowe ratio test threshold
    ratio_threshold: float = Field(ge=0., le=1., default=0.8)

    sampler: NonUniformSpaceSampler
    ref_daisy: DaisyDescriptor
    target_daisy: DaisyDescriptor

    def __init__(self, 
                 image_pair: ImagePair, images: list[ImageData], 
                 resolution: int, min_depth: float, max_depth: float,
                 sigma: float, ratio_threshold: float,
                 daisy_params: DaisyParameters):
        ref_image = images[image_pair.ref_id]
        target_image = images[image_pair.target_id]

        sampler = NonUniformSpaceSampler(
            r = resolution,
            ref = ref_image.camera,
            target = target_image.camera,
        )

        super().__init__(
            ref_image = ref_image,
            target_image = target_image,

            baseline_angle_deg = image_pair.baseline_angle_deg,
            scale_ratio = image_pair.scale_ratio,

            full_min_depth = min_depth,
            full_max_depth = max_depth,

            sigma = sigma,
            ratio_threshold = ratio_threshold,

            sampler = sampler,
            ref_daisy = DaisyDescriptor(params=daisy_params.scale(image_pair.scale_ratio)),
            target_daisy = DaisyDescriptor(params=daisy_params)
        )
    
    def _filter_bounds(self, points: npt.NDArray[np.int32], image: ImageData) -> npt.NDArray[np.int32]:
        """Filters out points that don't fit within the given image's bounds
        """
        dimensions = (self.target_image.image_height, self.target_image.image_width)

        return points[np.all(np.logical_and(points >= (0, 0), points < dimensions), axis=1)]

    def _ref_epipolar_angle(self, y: int, x: int) -> np.float64:
        ty, tx = sample_single(self.ref_image.camera, self.target_image.camera, np.array([y, x, 1.]), self.full_min_depth)[:2]
        y2, x2 = sample_single(self.target_image.camera, self.ref_image.camera, np.array([ty, tx, 1.]), self.full_max_depth)[:2]

        return np.arctan2(y2-y, x2-x)

    def _target_epipolar_angle(self, y: int, x: int) -> np.float64:
        ry, rx = sample_single(self.target_image.camera, self.ref_image.camera, np.array([y, x, 1.]), self.full_min_depth)[:2]
        y2, x2 = sample_single(self.ref_image.camera, self.target_image.camera, np.array([ry, rx, 1.]), self.full_max_depth)[:2]

        return np.arctan2(y2-y, x2-x)

    @dataclass
    class DepthDistribution:
        probabilities: npt.NDArray[np.float64]
        points_3d: npt.NDArray[np.float64]
        depths: npt.NDArray[np.float64]
        target_points: npt.NDArray[np.int32]

    def _calculate_distribution_for_pixel(self, 
                                           y: int, x: int,
                                           min_depth: float, max_depth: float
                                           ) -> DepthDistribution | None:
        """Calculates the depth probability distribution at the given pixel (y, x)
        with the given min_ and max_depth

        Returns three arrays (probabilities, points_3d, depths), or None if the point
        maps to no points in the target image
        """
        target_points, points_3d, depths = self.sampler.sample_uniform(np.array([x, y, 1.]), min_depth, max_depth)
        # Filter out points that don't fall within image bounds
        filtered_target = self._filter_bounds(target_points, self.target_image)

        if filtered_target.size < 10: return None

        self.ref_daisy.set_descriptor_rotation(self._ref_epipolar_angle(y, x))

        x1, y1 = target_points[0]
        x2, y2 = target_points[-1]

        self.target_daisy.set_descriptor_rotation(np.arctan2(y2-y1, x2-x1))

        # print(filtered_target)

        ref_descriptor = self.ref_daisy.get_descriptor_at_point(x, y)
        target_descriptors = self.target_daisy.get_descriptors_at_points(filtered_target)

        # probabilities = np.exp(-np.linalg.norm(ref_descriptor - target_descriptors, axis=1) / self.sigma)
        probabilities = np.linalg.norm(ref_descriptor - target_descriptors, axis=1)

        # return self.DepthDistribution(probabilities / np.sum(probabilities), points_3d, depths, filtered_target)
        return self.DepthDistribution(probabilities, points_3d, depths, filtered_target)

    def _calculate_most_likely_depth_for_pixel(self,
                                               y: int, x: int,
                                               min_depth: float, max_depth: float
                                               ) -> tuple[np.float64, npt.NDArray[np.float64]] | None:
        dist = self._calculate_distribution_for_pixel(y, x, min_depth, max_depth)

        if dist is None: return None

        # print(f"({x}, {y}) depths:", dist.depths)

        # second, first = np.argpartition(dist.probabilities, -2)[-2:]
        first, second = np.argpartition(dist.probabilities, 2)[:2]
        # print("lowe ratio:", dist.probabilities[first] / dist.probabilities[second])
        print("dists:", dist.probabilities[first], dist.probabilities[second])

        if dist.probabilities[first] / dist.probabilities[second] <= self.ratio_threshold:
            # if dist.probabilities[first] / dist.probabilities[second] > 1.0:
            # print(f"first: {first}, second: {second}")
            # print(f"first prob: {probabilities[first]}, second prob: {probabilities[second]}")
            # print(f"max prob: {np.max(probabilities)}")
            return (dist.depths[first], dist.points_3d[first], dist.target_points[first]) # type: ignore
        else:
            return None

    def _calculate_single(self, y: int, x: int, depth: float):
        ty, tx = sample_single(self.ref_image.camera, self.target_image.camera, np.array([y, x, 1.]), depth)[:2]

        self.ref_daisy.set_descriptor_rotation(self._ref_epipolar_angle(y, x))
        self.target_daisy.set_descriptor_rotation(self._target_epipolar_angle(ty, tx))

        ref_descriptor = self.ref_daisy.get_descriptor_at_point(x, y)
        target_descriptor = self.target_daisy.get_descriptor_at_point(round(tx), round(ty))

        p = np.exp(-np.linalg.norm(ref_descriptor - target_descriptor) / self.sigma)

        return p

    def estimate_depth(self) -> npt.NDArray[np.float64]:
        """Estimates depth for every point in the reference image
        """
        self.ref_daisy.set_image(self.ref_image.image)
        self.target_daisy.set_image(self.target_image.image)

        # print(self.ref_daisy.get_descriptor_at_point(1000, 400))
        # print(self.ref_daisy.get_descriptors_at_points(np.array([[400, 1000]])))

        # --- 1. Compute full probability distribution for sparse points ---- #

        SPARSENESS = 100

        xs = list(range(SPARSENESS, self.ref_image.image_width - SPARSENESS, SPARSENESS))
        ys = list(range(SPARSENESS, self.ref_image.image_height - SPARSENESS, SPARSENESS))

        jobs = [(1000, 1000, self.full_min_depth, self.full_max_depth)]
        # jobs = [(y, x, self.full_min_depth, self.full_max_depth) for y in ys for x in xs]

        return [self._calculate_most_likely_depth_for_pixel(*j) for j in jobs], jobs

        # return execute_parallel(
        #     self._calculate_most_likely_depth_for_pixel,
        #     jobs
        # ), jobs

        # print(a:=self._calculate_single(1000, 1000, 20))
        # print(b:=self._calculate_single(1000, 1000, 21))
        # print(b/a)
        # print(a:=self._calculate_most_likely_depth_for_pixel(1000, 1000, self.full_min_depth, self.full_max_depth))
        # return a

        # print(sparse_points)

        # --- 2. Compute smoothed probability distribution for neighbors ---- #



def test():
    from image.dataset import Datasets
    from image.image_loader import load_images_from_dataset

    from image.image_pairer import ImagePairer

    import matplotlib.pyplot as plt
    from pycolormap_2d import ColorMap2DCubeDiagonal

    ds = Datasets.FOUNTAIN

    ims = load_images_from_dataset(ds)
    p = ImagePairer(MIN_DEPTH=ds.min_depth, MAX_DEPTH=ds.max_depth)
    pairs = p.pair(ims)

    im1 = ims[id1:=pairs[0].ref_id]
    im2 = ims[id2:=pairs[0].target_id]

    print(pairs[0].scale_ratio)

    est = DepthEstimator(pairs[0], ims, 50, ds.min_depth, ds.max_depth, 1., 0.8, DaisyParameters(R=16, Q=4, T=8, H=8))

    aa, j = est.estimate_depth()
    
    _, axes = plt.subplots(1, 2)
    axes = axes.flatten()

    axes[0].imshow(im1.image, cmap="gray")
    axes[0].title.set_text(f"image {id1}")
    axes[1].imshow(im2.image, cmap="gray")
    axes[1].title.set_text(f"image {id2}")

    cm = ColorMap2DCubeDiagonal(range_x=(0, ds.image_width), range_y=(0, ds.image_height))

    for y, x, _, _ in j:
        axes[0].plot(x, y, color=cm(x, y)/255, marker=".")

    for i, a in enumerate(aa):
        if a is None: continue
        axes[1].plot(a[2][1], a[2][0], color=cm(j[i][1], j[i][0])/255, marker=".")
    # axes[1].plot(a[2][1], a[2][0], color="cyan", marker=".")

    plt.show()

    # print(est._calculate_single(1000, 1000, 20))