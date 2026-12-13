from image.dataset import DatasetInfo

from camera.camera_builder import CameraBuilder
from image.image_data import ImageData

from point.point_cloud import PointCloud

import os

def load_image(dataset: DatasetInfo, image_id: int, data_dir: str) -> ImageData:
    """"""
    if not dataset.is_id_valid(image_id):
        raise ValueError(f"Image id {image_id} doesn't exist in dataset \"{dataset.root}\"")

    # root_path = f"./data/{dataset.root}/"
    root_path = os.path.join(data_dir, dataset.root)

    camera_filename = dataset.camera_format.format(image_id)
    image_filename = dataset.image_format.format(image_id)

    # camera_path = root_path + f"{dataset.camera_directory}/{camera_filename}"
    # image_path = root_path + f"{dataset.image_directory}/{image_filename}"
    camera_path = os.path.join(root_path, dataset.camera_directory, camera_filename)
    image_path = os.path.join(root_path, dataset.image_directory, image_filename)

    builder = CameraBuilder()
    camera = builder.camera_from_ppm(camera_path)  # Will have to be adapted if a different camera format appears

    if dataset.calibration_point_directory is not None:
        assert dataset.calibration_point_format is not None

        calib_point_filename = dataset.calibration_point_format.format(image_id)
        # calibration_point_path = root_path + f"{dataset.calibration_point_directory}/{calibration_point_filename}"
        calib_point_path = os.path.join(root_path, dataset.calibration_point_directory, calib_point_filename)

        calibration_points = PointCloud.from_ppm(calib_point_path)
    else:
        calibration_points = None

    return ImageData(image_path, dataset.image_width, dataset.image_height, camera, calibration_points)

def load_images_from_dataset(dataset: DatasetInfo, data_dir: str) -> list[ImageData]:
    return [
        load_image(dataset, i, data_dir) for i in 
        (range(dataset.image_ids) if isinstance(dataset.image_ids, int) else dataset.image_ids)
    ]
