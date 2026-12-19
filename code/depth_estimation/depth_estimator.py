from dataclasses import dataclass

from daisy_descriptor.daisy_descriptor import DaisyDescriptor, DaisyParameters
from depth_estimation.non_uniform_space_sampler import NonUniformSpaceSampler, sample_single
from image.image_data import ImageData
from image.image_pair import ImagePair
from camera.camera import Camera

from pydantic import BaseModel, Field, model_validator

import numpy as np
import numpy.typing as npt

HALF_PI = np.pi / 2

class DepthEstimator(BaseModel):
    """Class that performs depth estimation for every pixel in a reference image, given a target image
    """
    # min and max depth for full depth probability distribution (i.e. not smoothed via neighbors)
    full_min_depth: float = Field(gt=0., default=0.5)
    full_max_depth: float = Field(gt=0., default=25.)

    @model_validator(mode="after")
    def verify_depth_range(self):
        if self.full_min_depth > self.full_max_depth:
            raise ValueError("Maximum depth cannot be less than minimum depth")

        return self

    # Distribution smoothness
    sigma: float = Field(gt=0., default=1.)
    # Lowe ratio test threshold
    ratio_threshold: float = Field(ge=0., le=1., default=0.8)

    _sampler: NonUniformSpaceSampler

    _ref_daisy: DaisyDescriptor
    _target_daisy: DaisyDescriptor

    _baseline_angle_deg: float
    _scale_ratio: float

    _SPARSE_X_POINTS = 50
    _SPARSE_Y_POINTS = 50

    def __init__(self, 
                 image_pair: ImagePair, images: list[ImageData], 
                 resolution: int, min_depth: float, max_depth: float,
                 sigma: float, ratio_threshold: float,
                 daisy_params: DaisyParameters):
        super().__init__(
            full_min_depth = min_depth,
            full_max_depth = max_depth,

            sigma = sigma,
            ratio_threshold = ratio_threshold
        )

        self._ref_image = images[image_pair.ref_id]
        self._target_image = images[image_pair.target_id]

        self._sampler = NonUniformSpaceSampler(
            r = resolution,
            ref = self._ref_image.camera,
            target = self._target_image.camera,
        )

        self._ref_daisy = DaisyDescriptor(params=daisy_params.scale(image_pair.scale_ratio))
        self._target_daisy = DaisyDescriptor(params=daisy_params)

        self._ref_daisy.set_image(self._ref_image.image)
        self._target_daisy.set_image(self._target_image.image)

        self._baseline_angle_deg = image_pair.baseline_angle_deg
        self._scale_ratio = image_pair.scale_ratio
    
    def _filter_bounds(self, points: npt.NDArray[np.int32]) -> npt.NDArray[np.bool]:
        """Filters out points that don't fit within the given image's bounds
        """
        dimensions = (self._target_image.image_height, self._target_image.image_width)

        return np.all(np.logical_and(points >= (0, 0), points < dimensions), axis=1)

    def _epipolar_angle(self, y: int, x: int, fr: Camera, to: Camera) -> np.float64:
        cx, cy, _ = fr.project_world_points(np.array([to.C]))[0]
        
        angle = np.arctan2(y-cy, x-cx)

        if angle > HALF_PI: angle = angle - np.pi
        if angle < -HALF_PI: angle = angle + np.pi

        return angle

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

        Returns four arrays (probabilities, points_3d, depths, target_points),
        or None if the point maps to no points in the target image
        """
        sample = self._sampler.sample_uniform(np.array([x, y, 1.]), min_depth, max_depth)
        target_points, points_3d, depths = sample.image_points, sample.points_3d, sample.depths

        # Filter out points that don't fall within image bounds
        bounds_filter = self._filter_bounds(target_points)

        target_points = target_points[bounds_filter]

        if target_points.size < 10: return None

        # Set descriptor angles following epipolar lines

        ref_angle = self._epipolar_angle(y, x, self._ref_image.camera, self._target_image.camera)
        self._ref_daisy.set_descriptor_rotation(ref_angle)

        yt, xt = target_points[0]
        target_angle = self._epipolar_angle(yt, xt, self._target_image.camera, self._ref_image.camera)
        self._target_daisy.set_descriptor_rotation(target_angle)

        ref_descriptor = self._ref_daisy.get_descriptor_at_point(x, y)
        target_descriptors = self._target_daisy.get_descriptors_at_points(target_points)
        
        probabilities = np.linalg.norm(ref_descriptor - target_descriptors, axis=1)
        # probabilities = np.exp(-np.linalg.norm(ref_descriptor - target_descriptors, axis=1) / self.sigma)

        return self.DepthDistribution(
            probabilities, 
            points_3d[bounds_filter], depths[bounds_filter], 
            target_points
        )
    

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

        # -- Non-max suppression -- #

        first = int(np.argmin(dist.probabilities))
        best_dist = dist.probabilities[first]
        nms_radius = max(1, int(np.ceil(self._target_daisy.descriptor_size / max(1, self._sampler.r))))

        masked = dist.probabilities.copy()
        masked[max(0, first - nms_radius) : min(len(masked), first + nms_radius + 1)] = np.inf
        second_dist = float(np.min(masked))

        if not np.isfinite(second_dist) or second_dist <= 0.0:
            return None

        # -- Confidence filtering & parabolic sub-pixel refinement -- #

        if best_dist / second_dist <= self.ratio_threshold:
            refined_depth = dist.depths[first]
            refined_pt = dist.points_3d[first]
            if 0 < first < len(dist.probabilities) - 1:
                d0 = dist.probabilities[first - 1]
                d1 = best_dist
                d2 = dist.probabilities[first + 1]
                denom = d0 - 2.0 * d1 + d2
                if denom > 1e-12:
                    offset = float(np.clip(0.5 * (d0 - d2) / denom, -0.5, 0.5))
                    if offset >= 0.0:
                        refined_depth = (1.0 - offset) * dist.depths[first] + offset * dist.depths[first + 1]
                        refined_pt = (1.0 - offset) * dist.points_3d[first] + offset * dist.points_3d[first + 1]
                    else:
                        w = -offset
                        refined_depth = (1.0 - w) * dist.depths[first] + w * dist.depths[first - 1]
                        refined_pt = (1.0 - w) * dist.points_3d[first] + w * dist.points_3d[first - 1]
            return (refined_depth, refined_pt, dist.target_points[first]) # type: ignore
        else:
            return None

    def _estimate_depths_at(self, points: list[tuple[int, int, float, float]], 
                            depths: npt.NDArray[np.float64],
                            points_3d: npt.NDArray[np.float64],
                            target_points: npt.NDArray[np.float64]) -> list[tuple[int, int, float, float]]:
        """Fills in the given matrices with the depth estimation results at the given points.

        Returns a list of empty neighbors (for breadth-first filling).
        """
        h, w = self._ref_image.image.shape

        empty_neighbors: list[tuple[int, int, float, float]] = []

        for y, x, min_d, max_d in points:
            # If depth is already calculated here, skip it
            if not np.isneginf(depths[y, x]) and not np.isnan(depths[y, x]): continue

            # print(f":: Processing ({x}, {y})")

            likely = self._calculate_most_likely_depth_for_pixel(y, x, min_d, max_d)

            if likely is not None:
                depth, point_3d, target_point = likely

                depths[y, x] = depth
                points_3d[y, x, :] = point_3d
                target_points[y, x, :] = target_point

                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny = y+dy; nx = x+dx

                    if ny >= 0 and ny < h and nx >= 0 and nx < w:
                        # Smoothed search
                        empty_neighbors.append((ny, nx, max(depth-2.5, min_d), min(depth+2.5, max_d)))
            else:
                depths[y, x] = np.nan

        return empty_neighbors

    def estimate_depth(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Estimates depth for every point in the reference image
        """
        depths = np.full_like(self._ref_image.image, -np.inf, dtype=np.float64)
        points_3d = np.full(self._ref_image.image.shape + (3,), -np.inf, dtype=np.float64)
        target_points = np.full(self._ref_image.image.shape + (2,), -np.inf, dtype=np.float64)

        # --- 1. Start with full probability distribution for sparse points ---- #

        X_SPARSE = self._ref_image.image_width // self._SPARSE_X_POINTS
        Y_SPARSE = self._ref_image.image_height // self._SPARSE_Y_POINTS

        xs = range(X_SPARSE, self._ref_image.image_width - X_SPARSE, X_SPARSE)
        ys = range(Y_SPARSE, self._ref_image.image_height - Y_SPARSE, Y_SPARSE)

        unprocessed_points = [(y, x, self.full_min_depth, self.full_max_depth) for y in ys for x in xs]

        # --- 2. Compute smoothed probability distribution for neighbors ---- #

        while len(unprocessed_points) > 0:
            unprocessed_points = self._estimate_depths_at(unprocessed_points, depths, points_3d, target_points)

        found_points = np.logical_not(np.logical_or(np.isnan(depths), np.isneginf(depths)))
        
        return depths[found_points], points_3d[found_points]

def test():
    from image.dataset import Datasets
    from image.image_loader import load_images_from_dataset

    from image.image_pairer import ImagePairer

    import matplotlib.pyplot as plt
    from pycolormap_2d import ColorMap2DCubeDiagonal

    # import cv2 as cv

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

        print(f"Pair {pair.ref_id}<->{pair.target_id}")
        print("Ref ref:", est._epipolar_angle(1000, 1000, est._ref_image.camera, est._target_image.camera))
        # print("New ref:", est._ref_epipolar_angle(1000, 1000))

        us = est._sampler.sample_uniform(np.array([1000, 1000, 1.]), 0.5, 25.)
        target_points, points_3d, depths = us.image_points, us.points_3d, us.depths

        y1, x1 = target_points[0]
        y2, x2 = target_points[-1]

        print("Target:", est._epipolar_angle(y1, x1, est._target_image.camera, est._ref_image.camera))
        # print(est._ref_epipolar_angle2(1000, 1000))
        # print(est._target_epipolar_angle2(1000, 1000))
        # print(est._target_epipolar_angle(1000, 1000))

        # print(est._baseline_angle_deg)

        _, p3d = est.estimate_depth()

        # res = np.concat((res, p3d), axis=0)
        # print(res.shape)
        # res.append(np.unique(p3d, axis=0))
        res.append(p3d)
        print("Points:", p3d.shape[0])

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    print("Total points:", sum(p.shape[0] for p in res))

    ax.set_xlabel('X Label')
    ax.set_ylabel('Y Label')
    ax.set_zlabel('Z Label')

    for i, p in enumerate(res):
        # if i != 0:continue
        print(f"Pair {pairs[i].ref_id}<->{pairs[i].target_id}: {p.shape[0]} points")
        ax.scatter(p[::1000, 0], p[::1000, 1], p[::1000, 2], label=f"Pair {pairs[i].ref_id}<->{pairs[i].target_id}", marker=".") # type: ignore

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
