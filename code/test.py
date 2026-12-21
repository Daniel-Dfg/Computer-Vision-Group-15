import cpp_emvs as ce

from image.dataset import Datasets
from image.image_loader import load_images_from_dataset
from image.image_pairer import ImagePairer
from daisy_descriptor.daisy_descriptor import DaisyParameters, DaisyDescriptor

from depth_estimation.non_uniform_space_sampler import NonUniformSpaceSampler

from depth_estimation.estimate_depth import estimate_depth
from depth_estimation.depth_estimator import DepthEstimator
from depth_estimation.consistency_filter import ConsistencyFilter

from accuracy_check.read_ply import read_ply, read_ground_truth
from accuracy_check.calculate_error import calculate_error

from point.point_cloud import PointCloud
from point.voxel_grid import VoxelGridFilter
# from cpp.emvs_module import test_print_ndarray, add

import os

from util.plot import *

if __name__ == "__main__":
    import numpy as np

    import matplotlib.pyplot as plt

    # ce.inspect(np.array([[[1.], [3.], [2.]]]))
    # ce.inspect(np.array([[1.]]), np.array([[1.]]), np.array([1.]), np.array([[1.]]), (1., 1., 1.))
    # fig = plt.figure()
    # ax = fig.add_subplot(projection="3d")


    ds = Datasets.FOUNTAIN

    C = [1, 2, 3, 4, 5]

    project_root = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_root, "..", "data")

    images = load_images_from_dataset(ds, data_dir)
    pairer = ImagePairer()

    # intermediate = PointCloud(points=read_ply(os.path.join(project_root, "..", "..", "(3520.01 seconds) fountain_intermediate.ply"), 1))
    clouds: dict[int, PointCloud] = {}

    for i in range(len(images)):
        clouds[i] = read_ply(os.path.join(project_root, "..", "..", f"intermediate_{i}.ply"), 1)
        print(f"Read intermediate_{i}.ply")
        # if i == 2: break

    voxel = VoxelGridFilter(voxel_size=0.02)
    ground_truth = read_ground_truth(ds, data_dir, 1)
    print("Read ground truth")

    total_points = []
    outlier_counts = []

    closest_neighbors: dict[int, list[int]] = {}

    for i in range(len(images)):
        others = [other for other in clouds.keys() if other != i]
        others.sort(key=lambda other, im = i: abs(1. - pairer.compute_scale_ratio(images[im], images[other], pairer.MIN_DEPTH, pairer.MAX_DEPTH)))
        
        closest_neighbors[i] = others

        # if i == 2: break

    print(closest_neighbors)

    for c in C:
        print(f"Starting C = {c}")
        # filter_stage = ConsistencyFilter(
        #     min_consistent_views=c,
        #     tolerance_thresh=0.02
        # )
        filter_stage = ce.XConsistencyFilter(c, 0.02)

        xclouds = {i: p.to_XPointCloud() for i, p in clouds.items()}
        xcameras = {i: im.camera.to_XCamera() for i, im in enumerate(images)}

        filtered_clouds = filter_stage.filter(
            xclouds, xcameras, closest_neighbors
        )
        print("  Consistency filtered")

        final = voxel.filter([PointCloud.from_XPointCloud(xc) for xc in filtered_clouds.values()])
        print(f"  Voxel filtered, points = {len(final.points)}")

        total_points.append(len(final.points))

        errors = ce.xcalculate_error(list(xcameras.values()), final.to_XPointCloud(), ground_truth)
        print("  Error calculated")

        outlier_count = np.count_nonzero(errors >= 0.001)
        outlier_counts.append(outlier_count)

        print(f"Done for C = {c}, outlier count = {outlier_count}")

    # # print(errors < 0.6)
    with open("res.txt", "x") as f:
        for c, t, o in zip(C, total_points, outlier_counts):
            f.write(f"{c}\t{t}\t{o}\n")

    fig = plt.figure()
    plt.plot(C, outlier_counts)
    plt.xlabel("C")
    plt.ylabel("Outlier #")

    plt.show()
    
    # ims = load_images_from_dataset(ds, data_dir)
    # p = ImagePairer(MIN_DEPTH=ds.min_depth, MAX_DEPTH=ds.max_depth)
    # pairs = p.pair(ims)

    # pts = []

    # for pair in pairs:
    #     im1 = ims[id1:=pair.ref_id]
    #     im2 = ims[id2:=pair.target_id]

    #     # pyd = DaisyDescriptor(DaisyParameters().scale(pair.scale_ratio))
    #     # pyd.set_image(im2.image)
    #     # cxd = ce.XFastDaisySampler(ce.XDaisyParameters().scale(pair.scale_ratio), pyd._convolved_orientations)

    #     # pts = np.array([
    #     #     [500, 500],
    #     #     [400, 500],
    #     # ])

    #     # pydesc = pyd.get_descriptors_at_points(pts)
    #     # cxdesc = cxd.get_descriptors_at_points(pts, 0.)

    #     # print(pydesc - cxdesc)

    #     # de_ = DepthEstimator(pair, ims, 8, ds.min_depth, ds.max_depth, 1., 0.8, DaisyParameters())
    #     d = estimate_depth(im1, im2, pair, DaisyParameters(), 8, ds.min_depth, ds.max_depth, 1., 0.8)
    #     # d_ = de_.estimate_depth()

    #     print(f"Pair {id1} <> {id2}: {d.shape[0]} points")

    #     pts.append((d, id1, id2))

    #     # plot_points(d[::1000], ax, label=f"{id1} <> {id2}", marker=".")

    # fig = plt.figure()
    # ax = fig.add_subplot(projection="3d")

    # for (d, id1, id2) in pts:
    #     plot_points(d[::1000], ax, label=f"{id1} <> {id2}", marker=".")

    # plt.legend()
    # plt.show()

    # # im1 = ims[0]
    # # c1 = im1.camera

    # # print(c1.t)

    # # ce.inspect(
    # #     # c1.K, 
    # #     # c1.R, 
    # #     c1.t, 
    # #     # c1.C, 
    # #     # tuple(c1.distortion_coeffs.flatten())
    # # )

    # # print(ce.XCamera(
    # #     np.array([[1.]]), np.array([[1.]]), np.array([1.]), np.array([[1.]]), (1., 1., 1.)
    # # ))
