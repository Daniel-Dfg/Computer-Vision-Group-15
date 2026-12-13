import cpp_emvs as ce

from image.dataset import Datasets
from image.image_loader import load_images_from_dataset
from image.image_pairer import ImagePairer
from daisy_descriptor.daisy_descriptor import DaisyParameters, DaisyDescriptor

from depth_estimation.non_uniform_space_sampler import NonUniformSpaceSampler

from depth_estimation.estimate_depth import estimate_depth
from depth_estimation.depth_estimator import DepthEstimator

from accuracy_check.read_ply import read_ply, read_ground_truth
from accuracy_check.calculate_error import calculate_error

from point.point_cloud import PointCloud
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
    

    ds = Datasets.BLENDER_SCENE

    project_root = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_root, "..", "data")

    images = load_images_from_dataset(ds, data_dir)

    calc = PointCloud(points=read_ply(os.path.join(data_dir, "blender_scene.ply"), 1))
    ground_truth = read_ground_truth(ds, data_dir, 1)

    print(ground_truth.shape)

    errors = calculate_error(images, calc, ground_truth)

    print(errors.shape)
    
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
