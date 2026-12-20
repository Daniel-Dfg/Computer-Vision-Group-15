# testing

import os
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from matplotlib.backend_bases import MouseButton

from image.dataset import Datasets
from image.image_loader import load_image, load_images_from_dataset
from image.image_pairer import ImagePairer
from daisy_descriptor.daisy_descriptor import DaisyParameters
from depth_estimation.estimate_depth import estimate_depth, ce as cpp_emvs_module
from depth_estimation.depth_estimator import DepthEstimator
from depth_estimation.consistency_filter import ConsistencyFilter
from depth_estimation.non_uniform_space_sampler import NonUniformSpaceSampler
from point.voxel_grid import VoxelGridFilter
from point.point_cloud import PointCloud
from accuracy_check.read_ply import read_ply, read_ground_truth
from accuracy_check.calculate_error import calculate_error

from util.plot import plot_camera, plot_common_visible_points, plot_placed_spheres, plot_points, plot_sphere, plot_visible_points

def run_pipeline(
    dataset=Datasets.FOUNTAIN,
    resolution: int = 8,
    ratio_threshold: float = 0.8,
    min_consistent_views: int = 3,
    consistency_tolerance: float = 0.05,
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
    daisy_params = DaisyParameters(R=15, Q=3, T=8, H=8)
    use_cpp = cpp_emvs_module is not None
    if not use_cpp:
        print("  (cpp_emvs C++ extension not built; using pure-Python DepthEstimator fallback)")

    def _estimate_pair(idx: int, pair):
        if use_cpp:
            pts = estimate_depth(
                images[pair.ref_id], images[pair.target_id], pair,
                daisy_params, resolution, dataset.min_depth, dataset.max_depth,
                1., ratio_threshold
            )
        else:
            estimator = DepthEstimator(
                image_pair=pair,
                images=images,
                resolution=resolution,
                min_depth=dataset.min_depth,
                max_depth=dataset.max_depth,
                sigma=1.0,
                ratio_threshold=ratio_threshold,
                daisy_params=daisy_params
            )
            _, pts = estimator.estimate_depth()
        print(f"  Pair {idx+1}/{len(pairs)} (ref={pair.ref_id}<->target={pair.target_id}): {pts.shape[0]} points")
        return idx, pair, pts

    num_workers = min(len(pairs), os.cpu_count() or 1, 2)
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = [pool.submit(_estimate_pair, idx, pair) for idx, pair in enumerate(pairs)]
        for future in as_completed(futures):
            idx, pair, points_3d = future.result()
            if len(points_3d) > 0:
                cloud = PointCloud(points=points_3d)
                baseline_rad = np.deg2rad(pair.baseline_angle_deg)
                cloud.compute_precision_scores(images[pair.ref_id].camera, baseline_rad)
                raw_clouds_by_image[pair.ref_id].append(cloud)

    # Consolidate candidate clouds per reference view
    candidate_clouds: dict[int, PointCloud] = {}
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
            candidate_clouds[img_id] = PointCloud(points=np.empty((0, 3)))

    total_candidates = sum(len(c.points) for c in candidate_clouds.values())
    print(f"Total candidate 3D points generated: {total_candidates}")

    # print("Creating intermediate .ply...")
    # for i, c in candidate_clouds.items():
    #     c.to_ply(os.path.join(project_root, "..", "..", f"intermediate_{i}.ply"))
    # all_points = np.concat([c.points for c in candidate_clouds.values()])
    # PointCloud(points=all_points).to_ply(os.path.join(project_root, "intermediate.ply"))

    # 4. Multi-View Consistency Filtering
    print("\n[4/5] Applying Multi-View Consistency Filter...")
    if use_cpp:
        filter_stage = cpp_emvs_module.XConsistencyFilter(min_consistent_views, consistency_tolerance)

        xclouds = {i: p.to_XPointCloud() for i, p in candidate_clouds.items()}
        xcameras = {i: im.camera.to_XCamera() for i, im in enumerate(images)}

        closest_neighbors: dict[int, list[int]] = {}
        
        for i in range(len(images)):
            others = [other for other in candidate_clouds.keys() if other != i]
            others.sort(key=lambda other, im = i: 
                abs(1. - pairer.compute_scale_ratio(images[im], images[other], pairer.MIN_DEPTH, pairer.MAX_DEPTH))
            )
            
            closest_neighbors[i] = others

        filtered_xclouds = filter_stage.filter(xclouds, xcameras, closest_neighbors)
        filtered_clouds = {i: PointCloud.from_XPointCloud(c) for i, c in filtered_xclouds.items()}
    else:
        filter_stage = ConsistencyFilter(
            min_consistent_views=min_consistent_views,
            tolerance_thresh=consistency_tolerance
        )
        filtered_clouds = filter_stage.filter(clouds=candidate_clouds, images=images, pairer=pairer)
    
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

    # calculate_error(images, final_cloud, np.array([]))
    # ground_truth = read_ground_truth(dataset, data_dir, 1)
    # errors = calculate_error(images, final_cloud, ground_truth)

    # print(errors)

if __name__ == "__main__":
    import sys, argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=Datasets.all_roots())
    args = parser.parse_args(sys.argv[1:])

    dataset = Datasets.get_from_root(args.dataset)

    run_pipeline(
        dataset=dataset if dataset is not None else Datasets.BLENDER_SCENE
    )