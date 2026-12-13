


import cv2
import numpy as np
import matplotlib.pyplot as plt

from image.dataset import Datasets
from image.image_loader import load_images_from_dataset
from image.image_pairer import ImagePairer

from depth_estimation.non_uniform_space_sampler import NonUniformSpaceSampler
from daisy_descriptor.daisy_descriptor import DaisyDescriptor, DaisyParameters

from util.plot import plot_camera, plot_points

def test():
    ds = Datasets.FOUNTAIN
    
    ims = load_images_from_dataset(ds)
    p = ImagePairer(MIN_DEPTH=ds.min_depth, MAX_DEPTH=ds.max_depth)
    pairs = p.pair(ims)

    ptss = []
    depth_ptss = []

    cvdaisy = cv2.xfeatures2d.DAISY.create(8, 2, 4, 4, cv2.xfeatures2d.DAISY_NRM_FULL)

    def single():
        pair = pairs[0]
        im1 = ims[pair.ref_id]   
        im2 = ims[pair.target_id]


        sampler = NonUniformSpaceSampler(r=8, ref=im1.camera, target=im2.camera)

        # p = np.array([741., 714., 1.])
        # p = np.array([1627., 1068., 1.])
        # p = np.array([1000., 500., 1.])
        p = np.array([1000., 1000., 1.])
        us = sampler.sample_uniform(p, 0.5, 25.)
        tp, p3d, ds = us.image_points, us.points_3d, us.depths

        dimensions = (im2.image_height, im2.image_width)
                    
        def filt(points): return np.all(np.logical_and(points >= (0, 0), points < dimensions), axis=1)

        f = filt(tp)
        tp = tp[f]
        p3d = p3d[f]

        im1_daisy = DaisyDescriptor(DaisyParameters().scale(pair.scale_ratio))
        im1_daisy.set_image(im1.image)

        im2_daisy = DaisyDescriptor(DaisyParameters())
        im2_daisy.set_image(im2.image)

        rd = im1_daisy.get_descriptor_at_point(int(p[0]), int(p[1]))
        td = im2_daisy.get_descriptors_at_points(tp)

        probabilities = np.linalg.norm(rd - td, axis=1)

        fig = plt.figure()
        ax = fig.add_subplot(2, 2, 1, projection="3d")

        first, second = np.argpartition(probabilities, 2)[:2]
        # if probabilities[first] / probabilities[second] <= 0.8:

        plot_points(p3d, ax, marker=".")
        plot_points(np.array([p3d[first]]), ax, marker="o")
        plot_camera(im1.camera, 0, 25, ax, color="orange")
        plot_camera(im2.camera, 2, 25, ax, color="green")

        im1ax = fig.add_subplot(2, 2, 3)
        im1ax.imshow(im1.image, cmap="gray")
        im1ax.plot(p[0], p[1], marker=".")
        im2ax = fig.add_subplot(2, 2, 4)
        im2ax.imshow(im2.image, cmap="gray")
        im2ax.plot([tp[0][1], tp[-1][1]], [tp[0][0], tp[-1][0]])
        im2ax.plot(tp[first][1], tp[first][0], marker=".", label="First")
        im2ax.plot(tp[second][1], tp[second][0], marker=".", label="Second")
        im2ax.title.set_text(f"Ratio: {probabilities[first]/probabilities[second]}")

        plt.legend()
        plt.show()

    def all():
        for pair in pairs:
            # pair = pairs[0]
            im1 = ims[pair.ref_id]
            im2 = ims[pair.target_id]

            sampler = NonUniformSpaceSampler(r=8, ref=im1.camera, target=im2.camera)

            SPARSENESS_X = 50
            SPARSENESS_Y = 50
            
            xs = range(SPARSENESS_X, im1.image_width - SPARSENESS_X, SPARSENESS_X)
            ys = range(SPARSENESS_Y, im1.image_height - SPARSENESS_Y, SPARSENESS_Y)

            dimensions = (im2.image_height, im2.image_width)
                
            def filt(points): return np.all(np.logical_and(points >= (0, 0), points < dimensions), axis=1)

            im1_daisy = DaisyDescriptor(DaisyParameters().scale(pair.scale_ratio))
            im1_daisy.set_image(im1.image)

            im2_daisy = DaisyDescriptor(DaisyParameters())
            im2_daisy.set_image(im2.image)

            pts = []
            depth_pts = []

            for x in xs: 
                # print(f"col {x}")
                for y in ys:
                    pt = np.array((float(x), float(y), 1.))

                    us = sampler.sample_uniform(pt, ds.min_depth, ds.max_depth)
                    target_points, p3d, depths = us.image_points, us.points_3d, us.depths

                    valid = filt(target_points)
                    target_points = target_points[valid]
                    p3d = p3d[valid]
                    depths = depths[valid]

                    # print(target_points)

                    if len(target_points) < 10: continue

                    ref_descriptor = im1_daisy.get_descriptor_at_point(x, y)
                    target_descriptors = im2_daisy.get_descriptors_at_points(target_points)

                    probabilities = np.linalg.norm(ref_descriptor - target_descriptors, axis=1)

                    # print(probabilities)
                    first, second = np.argpartition(probabilities, 2)[:2]

                    if probabilities[first] / probabilities[second] <= 0.85:
                        pts.append(p3d[first])

                    d = im1.camera.R.T @ im1.camera.inv_K @ pt
                    d = d / np.linalg.norm(d)

                    # depth_pts.append(im1.camera.C + d * depths[first])

            ptss.append(pts)
            depth_ptss.append(depth_pts)
            print(len(pts))

        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")

        

        for (pts, depth_pts) in zip(ptss, depth_ptss):
            # print(len(pts))
            pts = np.asarray(pts)
            depth_pts = np.asarray(depth_pts)

            # ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2])
            plot_points(pts, ax, marker=".")
            # plot_points(depth_pts, ax, marker="x")

        # ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2])
        # for pair in pairs[:1]:
        #     im1 = ims[pair.ref_id]
        #     im2 = ims[pair.target_id]
        #     # plot_camera(im1.camera, pair.ref_id, 25, ax, color="orange")
        #     # plot_camera(im2.camera, pair.target_id, 25, ax, color="green")

        #     # x = np.arange(10)
        #     # y = np.arange(10)
        #     x, y = np.meshgrid(range(-30, -10), range(-30, -10))

        #     n = im1.camera.principal_ray_direction()

        #     p1 = im1.camera.C + n * ds.min_depth
        #     p2 = im1.camera.C + n * ds.max_depth

        #     ps = np.array([p1, p2])

            # ax.scatter(ps[:, 0], ps[:, 1], ps[:, 2])


            # d = -np.dot(p, n)

            # z = (-n[0] * x - n[1] * y - d) / n[2]

            # ax.plot_wireframe(x, y, z, alpha=0.5)

        plt.show()

    all()