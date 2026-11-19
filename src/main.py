
# testing

from util.plot import plot_points


if __name__ == "__main__":
    # cam1 = Camera(0, )
    from camera.camera_builder import CameraBuilder
    from point.point_cloud import PointCloud
    from image.image_pairer import ImagePairer
    from image.image_data import ImageData

    import numpy as np
    import matplotlib.pyplot as plt

    b = CameraBuilder()

    dataset = "rathaus"
    id1 = 0
    id2 = 6
    calib = True

    cam1 = b.camera_from_ppm(f"./data/{dataset}/rdimage.00{id1}.ppm.camera")
    cam2 = b.camera_from_ppm(f"./data/{dataset}/rdimage.00{id2}.ppm.camera")

    calib1 = PointCloud.from_ppm(f"./data/{dataset}/rdimage.00{id1}.ppm.3Dpoints")
    calib2 = PointCloud.from_ppm(f"./data/{dataset}/rdimage.00{id2}.ppm.3Dpoints")

    pairer = ImagePairer(MIN_DEPTH=-40., MAX_DEPTH=20., SCREEN_WIDTH=3072, SCREEN_HEIGHT=2048)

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

    

    # fig = plt.figure()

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
    print("Scale ratio:", pairer.compute_scale_ratio(im1, im2, 0.5, 25.))
    print("Scale ratio (calib):", pairer.compute_scale_ratio(im1c, im2c, 0.5, 25.))

    # pairer.pair()