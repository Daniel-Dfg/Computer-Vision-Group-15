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
from util.plot import plot_camera, plot_common_visible_points, plot_placed_spheres, plot_points, plot_sphere, plot_visible_points


def test_compare():
    from camera.camera_builder import CameraBuilder
    from point.point_cloud import PointCloud
    from image.image_pairer import ImagePairer
    from image.image_data import ImageData

    import numpy as np
    import matplotlib.pyplot as plt

    b = CameraBuilder()

    dataset = "rathaus"
    id1 = 1
    id2 = 3
    calib = True

    cam1 = b.camera_from_ppm(f"./data/{dataset}/rdimage.00{id1}.ppm.camera")
    cam2 = b.camera_from_ppm(f"./data/{dataset}/rdimage.00{id2}.ppm.camera")

    calib1 = PointCloud.from_ppm(f"./data/{dataset}/rdimage.00{id1}.ppm.3Dpoints")
    calib2 = PointCloud.from_ppm(f"./data/{dataset}/rdimage.00{id2}.ppm.3Dpoints")

    pairer = ImagePairer(MIN_DEPTH=0.5, MAX_DEPTH=150.)

    # if calib:
    im1c = ImageData(f"./data/{dataset}/rdimage.00{id1}.ppm", 3072, 2048, cam1, calib1)
    im2c = ImageData(f"./data/{dataset}/rdimage.00{id2}.ppm", 3072, 2048, cam2, calib2)
    # else:
    im1 = ImageData(f"./data/{dataset}/rdimage.00{id1}.ppm", 3072, 2048, cam1)
    im2 = ImageData(f"./data/{dataset}/rdimage.00{id2}.ppm", 3072, 2048, cam2)


    print(f"Comparing {id1} and {id2}")

    # p = cam1.is_point_visible(np.array([-46.9593 ,-9.64615, 58.1032]), 3072, 2048)
    # s = calib1.points
    # pts = cam1._camera_points_to_world_space(calib1.points)
    ptss = [calib1.points, cam1.camera_points_to_world_space(calib1.points)]

    mean_depth = (pairer.MIN_DEPTH + pairer.MAX_DEPTH) / 2.
    offset = (pairer.MAX_DEPTH - pairer.MIN_DEPTH) / 20. * 2

    ref_space_spheres = np.array([
        [0., 0., mean_depth],
        [-offset, 0., mean_depth], [offset, 0., mean_depth],
        [0., -offset, mean_depth], [0., offset, mean_depth],
    ])

    world_spheres = cam1.camera_points_to_world_space(ref_space_spheres)

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    ax.set_zlabel('Z-axis')

    ax.set_aspect('equal', adjustable='box')

    print(world_spheres)

    for sphere in world_spheres:
        plot_sphere(sphere, offset / 2., ax, rstride=5, cstride=5, color="blue", alpha=0.1)

    p1 = cam1.get_visible_points(world_spheres, 3072, 2048)
    p2 = cam2.get_visible_points(world_spheres, 3072, 2048)

    vis = np.logical_and(p1, p2)

    # print(p)

    plot_points(world_spheres[vis], ax, color="green")
    plot_points(world_spheres[np.logical_not(vis)], ax, color="red")

    ray_size = 100.

    dir1 = np.asarray([cam1.C, cam1.C + cam1.principal_ray_direction() * ray_size])
    # dir2 = np.asarray([cam2.C.flat, cam2.C.flat + cam2.principal_ray_direction() * ray_size])

    ax.plot(dir1[:, 0], dir1[:, 1], dir1[:, 2], color="orange")   
    # ax.scatter(dir1[0, 0], dir1[0, 1], dir1[0, 2], color="orange")

    # ax.plot(dir2[:, 0], dir2[:, 1], dir2[:, 2], color="orange")   
    # ax.scatter(dir2[0, 0], dir2[0, 1], dir2[0, 2], color="orange")

    # for (i, pts) in enumerate(ptss):
    #     p = cam1.get_visible_points(pts, 3072, 2048)

    #     ax = fig.add_subplot(1, 2, i+1, projection="3d")
    
    #     ax.set_xlabel('X-axis')
    #     ax.set_ylabel('Y-axis')
    #     ax.set_zlabel('Z-axis')
    
    #     ax.set_aspect('equal', adjustable='box')
    
    #     print(p)
    
    #     # plot_points(cam1._world_points_to_camera_space(calib1.points[p]), ax)
    #     plot_points(pts[p], ax, color="green")
    #     plot_points(pts[np.logical_not(p)], ax, color="red")
    #     # plot_points(cam2._camera_points_to_world_space(calib2.points), ax)
    #     # plot_points(calib1.points, ax)
    
    #     dir = np.asarray([cam1.C.flat, cam1.C.flat + cam1.principal_ray_direction() * 100])
    #     # dir = np.asarray([[0, 0, 0], [0, 0, 100]])
    #     # dir = cam1._world_points_to_camera_space(np.array([cam1.C.flat, cam1.C.flat + cam1.principal_ray_direction() * 100]))
    
    #     ax.plot(dir[:, 0], dir[:, 1], dir[:, 2], color="orange")
    #     ax.scatter(dir[0, 0], dir[0, 1], dir[0, 2], color="orange")

    # plt.show()
    # print("visible count =", np.sum(p))
    # pp = cam1.project_world_point(s)
    # print("single:",pp)

    # print("Camera center:", im1c.camera_center())
    # print("Camera direction:", im1c.camera.principal_ray_direction())

    # for p in calib1.points:
    #     if (cam1.is_point_visible(p, 3072, 2048)):
    #         print("NFJSNF")

    # print(p)



    print("Baseline angle:", pairer.compute_baseline_angle(im1, im2))
    print("Baseline angle (calibration points):", pairer.compute_baseline_angle(im1c, im2c))
    print("Scale ratio:", pairer.compute_scale_ratio(im1, im2, pairer.MIN_DEPTH, pairer.MAX_DEPTH))
    print("Scale ratio (calib):", pairer.compute_scale_ratio(im1c, im2c, pairer.MIN_DEPTH, pairer.MAX_DEPTH))

    # pairer.pair()

def test_pairing():
    from camera.camera_builder import CameraBuilder
    from point.point_cloud import PointCloud
    from image.image_pairer import ImagePairer
    from image.image_data import ImageData

    import numpy as np
    import matplotlib.pyplot as plt

    # b = CameraBuilder()
    
    # dataset = "rathaus"
    # calib = True

    # images = [ImageData.from_epfl_dataset(dataset, i, calib) for i in range(7)]

    ds = Datasets.FOUNTAIN

    images = load_images_from_dataset(ds)

    # Plot

    cam1 = images[0].camera
    # cam2 = images[0].camera

    # fig = plt.figure()
    # ax = fig.add_subplot(projection="3d")

    # ax.set_xlabel('X-axis')
    # ax.set_ylabel('Y-axis')
    # ax.set_zlabel('Z-axis')

    # ax.set_aspect('equal', adjustable='box')
    # # ax.axis("scaled")

    # ray_size = ds.max_depth

    # id1 = 0
    # id2 = 4

    # im1c = images[id1]
    # im2c = images[id2]

    # im1 = load_image(ds, id1)
    # im1.calibration_points = None
    # im2 = load_image(ds, id2)
    # im2.calibration_points = None



    # # for (i, im) in enumerate(images):
    # #     print(im.camera.R)

    # #     plot_camera(im.camera, i, ray_size, ax)

    # plot_camera(im1.camera, id1, ray_size, ax, color="orange")
    # plot_camera(im2.camera, id2, ray_size, ax, color="blue")

    # # print(cam2.principal_ray_direction())

    # # spheres = plot_placed_spheres(im1.camera, im2.camera, ds, ax, rstride=5, cstride=5, color="blue", alpha=0.1)

    # # print(spheres)
    # assert im1c.calibration_points is not None
    # assert im2c.calibration_points is not None
    # all_vis = np.concat((im1c.calibration_points.points, im2c.calibration_points.points)) 

    # print(all_vis.shape)

    # # plot_common_visible_points(im1.camera, im2.camera, all_vis, ds, ax)

    # # plot_visible_points(im1.camera, all_vis, ds, ax) # type: ignore
    # # plot_visible_points(im1.camera, spheres, ds, ax) # type: ignore

    # # plot_points(all_vis, ax, color="orange", alpha=0.5, marker="v")
    # plot_points(im1c.calibration_points.points, ax, color="orange", alpha=0.5, marker="^")
    # plot_points(im2c.calibration_points.points, ax, color="blue", alpha=0.5, marker="^")

    # ax.set_xlim()
    
    

    # Pairing

    pairer = ImagePairer(MIN_DEPTH=ds.min_depth, MAX_DEPTH=ds.max_depth)

    # print("Baseline angle:", pairer.compute_baseline_angle(im1, im2))
    # print("Baseline angle (calibration points):", pairer.compute_baseline_angle(im1c, im2c))
    # print("Scale ratio:", pairer.compute_scale_ratio(im1, im2, pairer.MIN_DEPTH, pairer.MAX_DEPTH))
    # print("Scale ratio (calib):", pairer.compute_scale_ratio(im1c, im2c, pairer.MIN_DEPTH, pairer.MAX_DEPTH))

    # plt.show()

    print(pairer.pair(images))

def test_uniform_sampling():
    import numpy as np
    import matplotlib.pyplot as plt

    ds = Datasets.FOUNTAIN
    
    images = load_images_from_dataset(ds)

    id1, id2 = 0, 2
    im1, im2 = images[id1], images[id2]  # Images that would be paired by the pairer

    p = np.array([1000., 200., 1.])

    sampler = NonUniformSpaceSampler(r=1, ref=im1.camera, target=im2.camera)

    us = sampler.sample_uniform(p, ds.min_depth, ds.max_depth)
    points = us.image_points

    # fig = plt.figure()
    # ax = fig.add_subplot(projection="3d")

    # plot_camera(im1.camera, id1, 100, ax, color="orange")

    mat = im1.camera.R.T @ np.linalg.inv(im1.camera.K) @ p
    # dirs = mat[:,np.newaxis] * np.linspace(ds.min_depth, ds.max_depth)
    dirs = mat[:,np.newaxis] * np.array([ds.min_depth, ds.max_depth])
    pts = dirs.T + im1.camera.C

    # plot_points(pts, ax, color="blue")

    im2_epipolar = im2.camera.project_world_points(pts)
    # print(im2pts)

    # # a = self.target.K @ self.target.R @ self.ref.R.T @ np.linalg.inv(self.ref.K) @ p
    # a = im2.camera.K @ im2.camera.R @ im1.camera.R.T @ np.linalg.inv(im1.camera.K) @ p
    # b = im2.camera.K @ im2.camera.R @ (im1.camera.C.flatten() - im2.camera.C.flatten())

    # omega_min = ds.min_depth * a[2] + b[2]

    # u_min = (ds.min_depth * a[0] + b[0]) / omega_min
    # v_min = (ds.min_depth * a[1] + b[1]) / omega_min

    # u_max = (ds.max_depth * a[0] + b[0]) / (ds.max_depth * a[2] + b[2])
    # v_max = (ds.max_depth * a[1] + b[1]) / (ds.max_depth * a[2] + b[2])

    # print([u_min, v_min])
    # print([u_max, v_max])

    # fig = plt.figure()
    # ax = fig.add_subplot(projection="3d")

    # plot_camera(im1.camera, id1, 100, ax, color="orange")

    mat = im1.camera.R.T @ np.linalg.inv(im1.camera.K) @ p
    # dirs = mat[:,np.newaxis] * np.linspace(ds.min_depth, ds.max_depth)
    dirs = mat[:,np.newaxis] * np.array([ds.min_depth, ds.max_depth])
    pts = dirs.T + im1.camera.C

    # plot_points(pts, ax, color="blue")

    im2_epipolar = im2.camera.project_world_points(pts)
    # print(im2pts)

    # # a = self.target.K @ self.target.R @ self.ref.R.T @ np.linalg.inv(self.ref.K) @ p
    # a = im2.camera.K @ im2.camera.R @ im1.camera.R.T @ np.linalg.inv(im1.camera.K) @ p
    # b = im2.camera.K @ im2.camera.R @ (im1.camera.C.flatten() - im2.camera.C.flatten())

    # omega_min = ds.min_depth * a[2] + b[2]

    # u_min = (ds.min_depth * a[0] + b[0]) / omega_min
    # v_min = (ds.min_depth * a[1] + b[1]) / omega_min

    # u_max = (ds.max_depth * a[0] + b[0]) / (ds.max_depth * a[2] + b[2])
    # v_max = (ds.max_depth * a[1] + b[1]) / (ds.max_depth * a[2] + b[2])

    # print([u_min, v_min])
    # print([u_max, v_max])

    _, axes = plt.subplots(1, 2)
    axes = axes.flatten()

    axes[0].imshow(im1.image, cmap="gray")
    axes[0].title.set_text(f"image {id1}")
    axes[1].imshow(im2.image, cmap="gray")
    axes[1].title.set_text(f"image {id2}")

    axes[0].plot(p[0], p[1], color="cyan", marker=".")

    def plot_helper(pt, color):
        (_, u, v, _) = pt

        if u <= ds.image_width and u >= 0 and v < ds.image_height and v >= 0:
            axes[1].plot(u, v, color=color, marker=".")

    for pt in points[1:-1]:
        plot_helper(pt, "red")

    plot_helper(points[0], "cyan")
    plot_helper(points[-1], "yellow")

    axes[1].plot(im2_epipolar[:, 0], im2_epipolar[:, 1], color="lightgreen")

    # plt.gca().figure.canvas.draw()



    plt.show()


def run_pipeline(
    dataset=Datasets.FOUNTAIN,
    resolution: int = 8,
    ratio_threshold: float = 0.8,
    min_consistent_views: int = 2,
    consistency_tolerance: float = 0.02,
    voxel_size: float = 0.05,
    output_ply: str = "output_reconstruction.ply"
):
    print(f"=== Starting Multi-View Stereo Pipeline on root='{dataset.root}' ===")
    t0 = time.time()

    # 1. Load Dataset & Cameras
    print("\n[1/5] Loading dataset images and camera calibrations...")
    images = load_images_from_dataset(dataset)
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
        # estimator = DepthEstimator(
        #     image_pair=pair,
        #     images=images,
        #     resolution=resolution,
        #     min_depth=dataset.min_depth,
        #     max_depth=dataset.max_depth,
        #     sigma=1.0,
        #     ratio_threshold=ratio_threshold,
        #     daisy_params=daisy_params
        # )

        # _, points_3d = estimator.estimate_depth()
        points_3d = estimate_depth(
            images[pair.ref_id], images[pair.target_id], pair,
            daisy_params, resolution, dataset.min_depth,dataset.max_depth,
            1., ratio_threshold
        )
        print(f"  Total points: {points_3d.shape[0]}")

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

    # 4. Multi-View Consistency Filtering
    print("\n[4/5] Applying Multi-View Consistency Filter...")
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

    out_path = os.path.join("./", output_ply)
    final_cloud.to_ply(out_path)
    print(f"\nSuccessfully exported point cloud to: {out_path}")
    print(f"Pipeline completed in {time.time() - t0:.2f} seconds.")


if __name__ == "__main__":
    run_pipeline(dataset=Datasets.FOUNTAIN)