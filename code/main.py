# testing

import os
import time
import numpy as np
from matplotlib.backend_bases import MouseButton

from image.dataset import Datasets
from image.image_loader import load_image, load_images_from_dataset
from image.image_pairer import ImagePairer
from daisy_descriptor.daisy_descriptor import DaisyParameters
from depth_estimation.estimate_depth import estimate_depth
from depth_estimation.depth_estimator import DepthEstimator
from depth_estimation.consistency_filter import ConsistencyFilter
from depth_estimation.non_uniform_space_sampler import NonUniformSpaceSampler
from point.voxel_grid import VoxelGridFilter
from point.point_cloud import PointCloud
from accuracy_check.read_ply import read_ply, read_ground_truth
from accuracy_check.calculate_error import calculate_error

from util.plot import plot_camera, plot_common_visible_points, plot_placed_spheres, plot_points, plot_sphere, plot_visible_points

import cpp_emvs as ce

def run_pipeline(
    dataset=Datasets.FOUNTAIN,
    resolution: int = 8,
    ratio_threshold: float = 0.8,
    min_consistent_views: int = 3,
    consistency_tolerance: float = 0.02,
    voxel_size: float = 0.02,
    output_ply: str = "_reconstruction.ply"
):
    print(f"=== Starting Multi-View Stereo Pipeline on root='{dataset.root}' ===")
    t0 = time.time()

    project_root = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_root, "..", "data")

    # 1. Load Dataset & Cameras
    print("\n[1/5] Loading dataset images and camera calibrations...")
    images = load_images_from_dataset(dataset, data_dir)
    print(f"Loaded {len(images)} images.")

    # 2. Pair Images based on Baseline Angle and Scale Ratio
    print("\n[2/5] Pairing images based on baseline angle and scale...")
    pairer = ImagePairer(MIN_DEPTH=dataset.min_depth, MAX_DEPTH=dataset.max_depth)
    pairs = pairer.pair(images)
    print(f"Generated {len(pairs)} image pairs.")

    # 3. Dense Epipolar Depth Estimation & Precision Score Calculation
    print("\n[3/5] Estimating pairwise depth maps with DepthEstimator...")
    raw_clouds_by_image: dict[int, list[PointCloud]] = {i: [] for i in range(len(images))}
    daisy_params = DaisyParameters(R=8, Q=2, T=4, H=4)

    for idx, pair in enumerate(pairs):
        print(f"  Estimating pair {idx+1}/{len(pairs)}: Ref Image {pair.ref_id} <-> Target Image {pair.target_id}...")
        
        points_3d = estimate_depth(
            images[pair.ref_id], images[pair.target_id], pair,
            daisy_params, resolution, dataset.min_depth,dataset.max_depth,
            1., ratio_threshold
        )
        print(f"  Total points: {points_3d.shape[0]}")
        print(f"  Total time elapsed: {time.time() - t0:.2f} seconds.")

        if len(points_3d) > 0:
            cloud = PointCloud(points=points_3d)
            baseline_rad = np.deg2rad(pair.baseline_angle_deg)
            cloud.compute_precision_scores(images[pair.ref_id].camera, baseline_rad)
            raw_clouds_by_image[pair.ref_id].append(cloud)

    # Consolidate candidate clouds per reference view
    candidate_clouds: dict[int, PointCloud | None] = {}
    for img_id, cloud_list in raw_clouds_by_image.items():
        if cloud_list:
            all_pts = np.concatenate([c.points for c in cloud_list], axis=0)
            all_scores = (
                np.concatenate([c.precision_scores for c in cloud_list if c.precision_scores is not None], axis=0)
                if any(c.precision_scores is not None for c in cloud_list)
                else None
            )
            candidate_clouds[img_id] = PointCloud(points=all_pts, precision_scores=all_scores)
        else:
            candidate_clouds[img_id] = None

    total_candidates = sum(len(c.points) for c in candidate_clouds.values() if c is not None)
    print(f"Total candidate 3D points generated: {total_candidates}")

    # 4. Multi-View Consistency Filtering
    print("\n[4/5] Applying Multi-View Consistency Filter...")
    filter_stage = ce.XConsistencyFilter(
        min_consistent_views=min_consistent_views,
        tolerance_thresh=consistency_tolerance
    )

    # To C++ bindings
    # Only take the cameras and point clouds that have points
    xclouds = {i: p.to_XPointCloud() for i, p in candidate_clouds.items() if p is not None}
    xcameras = {i: im.camera.to_XCamera() for i, im in enumerate(images) if candidate_clouds[i] is not None}

    # Get closest cameras to each image
    closest_neighbors: dict[int, list[int]] = {}
    
    for i in range(len(images)):
        others = [other for other in candidate_clouds.keys() if other != i and candidate_clouds[other] is not None]
        others.sort(key=lambda other, im = i: abs(1. - pairer.compute_scale_ratio(images[im], images[other], pairer.MIN_DEPTH, pairer.MAX_DEPTH)))
        
        closest_neighbors[i] = others

    filtered_xclouds = filter_stage.filter(xclouds, xcameras, closest_neighbors)
    filtered_clouds = {i: PointCloud.from_XPointCloud(pc) for i, pc in filtered_xclouds.items()}

    total_consistent = sum(len(c.points) for c in filtered_clouds.values())
    print(f"Points remaining after consistency check: {total_consistent}")

    # 5. Voxel Grid Merging & Downsampling
    print("\n[5/5] Merging point clouds into Voxel Grid...")
    voxel_filter = VoxelGridFilter(voxel_size=voxel_size)
    valid_clouds = [c for c in filtered_clouds.values() if len(c.points) > 0]

    if not valid_clouds:
        print("Error: No consistent 3D points remained after filtering.")
        return

    final_cloud = voxel_filter.filter(valid_clouds)
    print(f"Final merged point cloud contains {len(final_cloud.points)} points.")

    out_path = os.path.join(project_root, dataset.root + output_ply)
    final_cloud.to_ply(out_path)
    print(f"\nSuccessfully exported point cloud to: {out_path}")
    print(f"Pipeline completed in {time.time() - t0:.2f} seconds.")

def check_error(
    point_cloud_path: str,
    dataset=Datasets.FOUNTAIN,
    ground_truth_downsample=1
):
    project_root = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_root, "..", "data")

    # Load point clouds

    point_cloud_abs_path = os.path.join(project_root, point_cloud_path)
    cloud = read_ply(point_cloud_abs_path)
    
    print(f"Loaded point cloud: {point_cloud_abs_path}")
    print(f"-- Points: {cloud.points.shape[0]}")

    ground_truth = read_ground_truth(dataset, data_dir, ground_truth_downsample)

    print(f"Loaded ground truth for dataset \"{dataset.root}\"")
    print(f"-- Points after downsampling by {ground_truth_downsample}: {ground_truth.shape[0]}")

    # Load cameras

    images = load_images_from_dataset(dataset, data_dir)
    xcameras = [im.camera.to_XCamera() for im in images]

    # Calculate error

    errors = ce.xcalculate_error(xcameras, cloud.to_XPointCloud(), ground_truth)
    outlier_count = np.count_nonzero(errors >= 0.001)

    filepath = os.path.join(point_cloud_abs_path)[:-4] + "_error.txt"

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"Outliers (error >= 0.1%): {outlier_count}\n")
        f.write("Errors:\n")

        for e in errors:
            f.write(f"{e}\n")

if __name__ == "__main__":
    import sys, argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", choices=Datasets.all_roots())
    parser.add_argument("--check-error", type=str)
    parser.add_argument("--downsample", type=int)
    
    args = parser.parse_args(sys.argv[1:])

    dataset = Datasets.get_from_root(args.dataset)
    dataset = dataset if dataset is not None else Datasets.BLENDER_SCENE

    if args.check_error is None:
        run_pipeline(dataset=dataset)
    else:
        check_error(
            point_cloud_path=args.check_error,
            dataset=dataset,
            ground_truth_downsample=args.downsample
        )