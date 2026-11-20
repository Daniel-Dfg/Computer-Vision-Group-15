
# testing

from image.dataset import Datasets
from image.image_loader import load_images_from_dataset
from util.plot import plot_camera, plot_common_visible_points, plot_placed_spheres, plot_points, plot_sphere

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

    pairer = ImagePairer(MIN_DEPTH=0.5, MAX_DEPTH=150., SCREEN_WIDTH=3072, SCREEN_HEIGHT=2048)

    # if calib:
    im1c = ImageData(f"./data/{dataset}/rdimage.00{id1}.ppm", cam1, calib1)
    im2c = ImageData(f"./data/{dataset}/rdimage.00{id2}.ppm", cam2, calib2)
    # else:
    im1 = ImageData(f"./data/{dataset}/rdimage.00{id1}.ppm", cam1)
    im2 = ImageData(f"./data/{dataset}/rdimage.00{id2}.ppm", cam2)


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

    dir1 = np.asarray([cam1.C.flat, cam1.C.flat + cam1.principal_ray_direction() * ray_size])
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



    # print("Baseline angle:", pairer.compute_baseline_angle(im1, im2))
    # print("Baseline angle (calibration points):", pairer.compute_baseline_angle(im1c, im2c))
    # print("Scale ratio:", pairer.compute_scale_ratio(im1, im2, pairer.MIN_DEPTH, pairer.MAX_DEPTH))
    # print("Scale ratio (calib):", pairer.compute_scale_ratio(im1c, im2c, pairer.MIN_DEPTH, pairer.MAX_DEPTH))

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

    ds = Datasets.HERZJEZU

    images = load_images_from_dataset(ds)

    # Plot

    cam1 = images[0].camera
    # cam2 = images[0].camera

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    ax.set_zlabel('Z-axis')

    ax.set_aspect('equal', adjustable='box')
    # ax.axis("scaled")

    ray_size = ds.max_depth

    for im in images:
        print(im.camera.R)

        plot_camera(im.camera, ray_size, ax)

    # plot_camera(cam1, ray_size, ax, color="orange")
    # plot_camera(cam2, ray_size, ax, color="blue")

    # print(cam2.principal_ray_direction())

    # spheres = plot_placed_spheres(cam1, cam2, ds, ax, rstride=5, cstride=5, color="blue", alpha=0.1)

    # print(spheres)

    # plot_common_visible_points(cam1, cam2, spheres, ds, ax)

    ax.set_xlim()
    
    plt.show()

    # Pairing

    pairer = ImagePairer(MIN_DEPTH=ds.min_depth, MAX_DEPTH=ds.max_depth, SCREEN_WIDTH=ds.image_width, SCREEN_HEIGHT=ds.image_height)

    print(pairer.pair(images))



if __name__ == "__main__":
    # cam1 = Camera(0, )
    test_pairing()