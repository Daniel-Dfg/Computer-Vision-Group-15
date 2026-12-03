from dataclasses import dataclass

from daisy_descriptor.daisy_descriptor import DaisyDescriptor, DaisyParameters
from depth_estimation.non_uniform_space_sampler import NonUniformSpaceSampler, sample_single
from image.image_data import ImageData
from image.image_pair import ImagePair

from pydantic import BaseModel, Field

import numpy as np
import numpy.typing as npt

from skimage.feature import daisy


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
            # ref_daisy = DaisyDescriptor(params=daisy_params),
            target_daisy = DaisyDescriptor(params=daisy_params)
        )

        self.ref_daisy.set_image(self.ref_image.image)
        self.target_daisy.set_image(self.target_image.image)

        # self._scikit_ref_daisy = daisy(
        #     self.ref_image.image, 1,
        #     int(self.ref_daisy.R), self.ref_daisy.Q,
        #     self.ref_daisy.H, self.ref_daisy.T
        # )
        # self._scikit_target_daisy = daisy(
        #     self.target_image.image, 1,
        #     int(self.target_daisy.R), self.target_daisy.Q,
        #     self.target_daisy.H, self.target_daisy.T
        # )
    
    def _filter_bounds(self, points: npt.NDArray[np.int32]) -> npt.NDArray[np.bool]:
        """Filters out points that don't fit within the given image's bounds
        """
        dimensions = (self.target_image.image_height, self.target_image.image_width)
        # dimensions = (self._scikit_target_daisy.shape[0], self._scikit_target_daisy.shape[1])

        return np.all(np.logical_and(points >= (0, 0), points < dimensions), axis=1)

    def _ref_epipolar_angle(self, y: int, x: int) -> np.float64:
        tx, ty = sample_single(self.ref_image.camera, self.target_image.camera, np.array([x, y, 1.]), self.full_min_depth)[:2]
        x2, y2 = sample_single(self.target_image.camera, self.ref_image.camera, np.array([tx, ty, 1.]), self.full_max_depth)[:2]

        # rc = self.ref_image.camera
        # tc = self.target_image.camera

        # inv = tc.R @ rc.R.T @ np.linalg.inv(rc.K) @ np.array([x, y, 1.])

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
        # if y >= self._scikit_ref_daisy.shape[0] or x >= self._scikit_ref_daisy.shape[1]:
        #     return None

        target_points, points_3d, depths = self.sampler.sample_uniform(np.array([x, y, 1.]), min_depth, max_depth)
        # Filter out points that don't fall within image bounds
        bounds_filter = self._filter_bounds(target_points)

        target_points = target_points[bounds_filter]

        if target_points.size < 10: return None

        self.ref_daisy.set_descriptor_rotation(self._ref_epipolar_angle(y, x))

        y1, x1 = target_points[0]
        y2, x2 = target_points[-1]

        # self.target_daisy.set_descriptor_rotation(np.arctan2(y2-y1, x2-x1))
        self.target_daisy.set_descriptor_rotation(np.arctan2(y2-y1, x2-x1))

        # print(filtered_target)

        ref_descriptor = self.ref_daisy.get_descriptor_at_point(x, y)
        target_descriptors = self.target_daisy.get_descriptors_at_points(target_points)
        # ref_descriptor = self._scikit_ref_daisy[y, x]
        # target_descriptors = self._scikit_target_daisy[filtered_target[:, 0], filtered_target[:, 1]]

        # print(filtered_target.shape)
        # print(target_descriptors.shape)

        # daisy()
        
        probabilities = np.linalg.norm(ref_descriptor - target_descriptors, axis=1)
        # probabilities = np.exp(-np.linalg.norm(ref_descriptor - target_descriptors, axis=1) / self.sigma)

        return self.DepthDistribution(
            probabilities, 
            points_3d[bounds_filter], depths[bounds_filter], 
            target_points
        )
        # return self.DepthDistribution(probabilities, points_3d[bounds_filter], depths[bounds_filter], filtered_target)
    

    def _calculate_most_likely_depth_for_pixel(self,
                                               y: int, x: int,
                                               min_depth: float, max_depth: float
                                               ) -> tuple[np.float64, npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
        dist = self._calculate_distribution_for_pixel(y, x, min_depth, max_depth)

        if dist is None: return None

        # print(f"({x}, {y}) depths:", dist.depths)

        # second, first = np.argpartition(dist.probabilities, -2)[-2:]
        # first, second = np.argpartition(dist.probabilities, 2)[:2]
        # print("lowe ratio:", dist.probabilities[first] / dist.probabilities[second])
        # print("dists:", dist.probabilities[first], dist.probabilities[second])

        # Non-max suppression
        # temp_first = np.argmin(dist.probabilities)
        # temp_first_value = dist.probabilities[temp_first]
        # r = int(np.floor(self.target_daisy.descriptor_size / self.sampler.r))
        # dist.probabilities[max(0, temp_first-r) : min(len(dist.probabilities), temp_first+r+1)] = np.nan
        # dist.probabilities[temp_first] = temp_first_value

        first, second = np.argpartition(dist.probabilities, 2)[:2]

        if dist.probabilities[first] / dist.probabilities[second] <= self.ratio_threshold:
        # if dist.probabilities[first] / dist.probabilities[second] >= self.ratio_threshold:
            # if dist.probabilities[first] / dist.probabilities[second] > 1.0:
            # print(f"first: {first}, second: {second}")
            # print(f"first prob: {probabilities[first]}, second prob: {probabilities[second]}")
            # print(f"max prob: {np.max(probabilities)}")
            return (dist.depths[first], dist.points_3d[first], dist.target_points[first]) # type: ignore
        else:
            return None

    def _estimate_depths_at(self, points: list[tuple[int, int, float, float]], 
                            depths: npt.NDArray[np.float64],
                            points_3d: npt.NDArray[np.float64],
                            target_points: npt.NDArray[np.float64]) -> list[tuple[int, int, float, float]]:
        """Fills in the given matrices with the depth estimation results at the given points.

        Returns a list of empty neighbors (for breadth-first filling).
        """
        h, w = self.ref_image.image.shape

        empty_neighbors: list[tuple[int, int, float, float]] = []

        for y, x, min_d, max_d in points:
            # If depth is already calculated here, skip it
            if not np.isneginf(depths[y, x]) and not np.isnan(depths[y, x]): continue

            # print(f"Processing ({x}, {y})")
            likely = self._calculate_most_likely_depth_for_pixel(y, x, min_d, max_d)

            if likely is not None:
                depth, point_3d, target_point = likely

                depths[y, x] = depth
                points_3d[y, x, :] = point_3d
                target_points[y, x, :] = target_point

                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny = y+dy; nx = x+dx

                    if ny >= 0 and ny < h and nx >= 0 and nx < w:
                        empty_neighbors.append((ny, nx, max(depth-2.5, min_d), min(depth+2.5, max_d)))
            else:
                depths[y, x] = np.nan

        return empty_neighbors

    def estimate_depth(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Estimates depth for every point in the reference image
        """
        depths = np.empty_like(self.ref_image.image, dtype=np.float64)
        depths.fill(-np.inf)
        points_3d = np.empty(self.ref_image.image.shape + (3,))
        points_3d.fill(-np.inf)
        target_points = np.empty(self.ref_image.image.shape + (2,))
        target_points.fill(-np.inf)

        # --- 1. Compute full probability distribution for sparse points ---- #

        SPARSENESS = 4

        xs = range(SPARSENESS, self.ref_image.image_width - SPARSENESS, SPARSENESS)
        ys = range(SPARSENESS, self.ref_image.image_height - SPARSENESS, SPARSENESS)

        unprocessed_points = [(y, x, self.full_min_depth, self.full_max_depth) for y in ys for x in xs]

        # --- 2. Compute smoothed probability distribution for neighbors ---- #

        while len(unprocessed_points) > 0:
            unprocessed_points = self._estimate_depths_at(unprocessed_points, depths, points_3d, target_points)

        # print("Total points:", total_points)
        # print("Ratio:", total_points / self.ref_image.image_width / self.ref_image.image_height)

        found_points = np.logical_not(np.logical_or(np.isnan(depths), np.isneginf(depths)))

        print((depths[found_points]))

        # return depths[found_points], points_3d[found_points], target_points[found_points]
        return depths[found_points], points_3d[found_points]




def test():
    from image.dataset import Datasets
    from image.image_loader import load_images_from_dataset

    from image.image_pairer import ImagePairer

    import matplotlib.pyplot as plt
    from pycolormap_2d import ColorMap2DCubeDiagonal

    import cv2 as cv

    ds = Datasets.BLENDER_SCENE

    ims = load_images_from_dataset(ds)
    p = ImagePairer(MIN_DEPTH=ds.min_depth, MAX_DEPTH=ds.max_depth)
    pairs = p.pair(ims)

    # pair = pairs[0]

    # im1 = ims[id1:=pair.ref_id]
    # im2 = ims[id2:=pair.target_id]

    # print(pair.scale_ratio)

    # est = DepthEstimator(pair, ims, 8, ds.min_depth, ds.max_depth, 1., 0.8, DaisyParameters(R=8, Q=2, T=4, H=4))

    # d, p3d = est.estimate_depth()

    res: list[npt.NDArray[np.float64]] = []

    for pair in pairs:
        est = DepthEstimator(pair, ims, 8, ds.min_depth, ds.max_depth, 1., 0.8, DaisyParameters(R=8, Q=2, T=4, H=4))

        _, p3d = est.estimate_depth()

        # res = np.concat((res, p3d), axis=0)
        # print(res.shape)
        # res.append(np.unique(p3d, axis=0))
        res.append(p3d)

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    print("Total points:", sum(p.shape[0] for p in res))

    ax.set_xlabel('X Label')
    ax.set_ylabel('Y Label')
    ax.set_zlabel('Z Label')

    for i, p in enumerate(res):
        # if i != 0:continue
        print(f"Pair {pairs[i].ref_id}<->{pairs[i].target_id}: {p.shape[0]} points")
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], label=f"Pair {pairs[i].ref_id}<->{pairs[i].target_id}", marker=".")

    ax.legend()
    # aa_sc, j_sc = est.estimate_depth(True)
    
    # _, axes = plt.subplots(1, 3)
    # # _, axes = plt.subplots(2, 2)
    # axes = axes.flatten()

    # axes[0].imshow(im1.image, cmap="gray")
    # axes[0].title.set_text(f"image {id1}")
    # axes[1].imshow(im2.image, cmap="gray")
    # axes[1].title.set_text(f"image {id2}")
    # # axes[2].imshow(im1.image, cmap="gray")
    # # axes[2].title.set_text(f"image {id1} (scikit)")
    # # axes[3].imshow(im2.image, cmap="gray")
    # # axes[3].title.set_text(f"image {id2} (scikit)")

    # # x = 500; y = 750
    # # dist = est._calculate_distribution_for_pixel(x, y, ds.min_depth, ds.max_depth)

    # # assert(dist is not None)

    # # axes[2].title.set_text("dists")

    # cm = ColorMap2DCubeDiagonal(range_x=(0, ds.image_width), range_y=(0, ds.image_height))


    # axes[0].plot(x, y, color=cm(x, y)/255, marker=".")

    # axes[1].scatter(
    #     # [dist.target_points[0][1], dist.target_points[-1][1]],
    #     # [dist.target_points[0][0], dist.target_points[-1][0]],
    #     dist.target_points[:, 1],
    #     dist.target_points[:, 0],
    #     color="cyan",
    #     marker="."
    # )
    # axes[1].scatter(
    #         [dist.target_points[0][1]],
    #         [dist.target_points[0][0]],
    #         color="yellow",
    #         marker="."
    #     )

    # axes[2].plot(dist.depths, dist.probabilities)

    # first, second = np.argpartition(dist.probabilities, 2)[:2]
    # axes[1].plot(dist.target_points[first][1], dist.target_points[first][0], color=cm(x, y)/255, marker=".")
    # axes[2].plot(dist.depths[first], dist.probabilities[first], color="red", marker="o")

    # # print(rd := est.ref_daisy.get_descriptor_at_point(x, y))
    # # print(td := est.target_daisy.get_descriptor_at_point(dist.target_points[first][1], dist.target_points[first][0]))
    # # print(np.sum(td))

    # g = est.target_daisy._oriented_grid_points + dist.target_points[first]
    # gg = est.ref_daisy._oriented_grid_points + (y, x)

    # axes[1].scatter(g[:, 1], g[:, 0], color="orange", marker="x")
    # axes[0].scatter(gg[:, 1], gg[:, 0], color="orange", marker="x")

    # for y in range(ds.image_height):
    #     for x in range(ds.image_width):
    #         axes[0].plot(x, y, color=cm(x, y)/255, marker=".")

    #         if not np.isnan(t[y, x, 0]):
    #             axes[1].plot(t[y, x, 1], t[y, x, 1], color=cm(x, y)/255, marker=".")

    # for y, x, _, _ in j:
    #     axes[0].plot(x, y, color=cm(x, y)/255, marker=".")

    # for i, a in enumerate(aa):
    #     if a is None: continue
    #     axes[1].plot(a[2][1], a[2][0], color=cm(j[i][1], j[i][0])/255, marker=".")

    # for y, x, _, _, _ in j_sc:
    #     axes[2].plot(x, y, color=cm(x, y)/255, marker=".")

    # for i, a in enumerate(aa_sc):
    #     if a is None: continue
    #     axes[3].plot(a[2][1], a[2][0], color=cm(j[i][1], j[i][0])/255, marker=".")
    # axes[1].plot(a[2][1], a[2][0], color="cyan", marker=".")

    plt.show()

    # print(est._calculate_single(1000, 1000, 20))
