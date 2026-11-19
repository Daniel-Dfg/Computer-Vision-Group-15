
# testing

if __name__ == "__main__":
    # cam1 = Camera(0, )
    from camera.camera_builder import CameraBuilder
    from point.point_cloud import PointCloud
    from image.image_pairer import ImagePairer
    from image.image_data import ImageData

    import numpy as np

    b = CameraBuilder()

    dataset = "rathaus"
    id1 = 3
    id2 = 4
    calib = True

    cam1 = b.camera_from_ppm(f"./data/{dataset}/rdimage.00{id1}.ppm.camera")
    cam2 = b.camera_from_ppm(f"./data/{dataset}/rdimage.00{id2}.ppm.camera")

    calib1 = PointCloud.from_ppm(f"./data/{dataset}/rdimage.00{id1}.ppm.3Dpoints")
    calib2 = PointCloud.from_ppm(f"./data/{dataset}/rdimage.00{id2}.ppm.3Dpoints")

    pairer = ImagePairer(MIN_DEPTH=-40., MAX_DEPTH=20.)

    # if calib:
    im1c = ImageData(f"./data/{dataset}/rdimage.00{id1}.ppm", cam1, calib1)
    im2c = ImageData(f"./data/{dataset}/rdimage.00{id2}.ppm", cam2, calib2)
    # else:
    im1 = ImageData(f"./data/{dataset}/rdimage.00{id1}.ppm", cam1)
    im2 = ImageData(f"./data/{dataset}/rdimage.00{id2}.ppm", cam2)

    # p = cam1.is_point_visible(np.array([-46.9593 ,-9.64615, 58.1032]), 3072, 2048)

    # for p in calib1.points:
    #     if (cam1.is_point_visible(p, 3072, 2048)):
    #         print("NFJSNF")

    # print(p)

    print("Baseline angle:", pairer.compute_baseline_angle(im1, im2))
    print("Baseline angle:", pairer.compute_baseline_angle(im1c, im2c))
    # print("Scale ratio:", pairer.compute_scale_ratio(im1, im2, -40., 20.))

    # pairer.pair()