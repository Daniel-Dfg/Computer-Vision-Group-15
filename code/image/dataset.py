from pydantic import BaseModel, Field, model_validator

class DatasetInfo(BaseModel):
    root: str
    # Number of images, or list of image ids in case of discontiguous numbering (e.g. brussel dataset)
    image_ids: int | list[int]

    # Subdirectories in the root folder that contain the data
    camera_directory: str
    image_directory: str
    calibration_point_directory: str | None

    # Format strings for each data type
    camera_format: str
    image_format: str
    calibration_point_format: str | None

    # Image dimensions
    image_width: int = Field(gt=0); image_height: int = Field(gt=0)
    # Depth range
    min_depth: float = Field(ge=0.); max_depth: float = Field(gt=0.)

    # Filename of ground truth
    ground_truth: str | None

    @model_validator(mode="after")
    def verify_depth_range(self):
        if self.min_depth > self.max_depth:
            raise ValueError("Maximum depth cannot be less than minimum depth")

        return self

    def is_id_valid(self, id: int) -> bool:
        if isinstance(self.image_ids, int):
            return id < self.image_ids
        else:
            return id in self.image_ids

class Datasets:
    # ---- Helpers ---- #

    @staticmethod
    def all_datasets() -> list[DatasetInfo]:
        return [
            Datasets.BLENDER_SCENE,         # home_made
            Datasets.FOUNTAIN,              # fountain-p11
            Datasets.HERZJEZU,              # herz-jesu-p8
            Datasets.HERZJEZU_LARGE,        # herz-jezu-p25
            Datasets.CASTLE_ENTRY_DENSE,    # entry-p10
            Datasets.CASTLE_DENSE,          # castle-p19
            Datasets.CASTLE_DENSE_LARGE,    # castle-p30
        ]

    @staticmethod
    def get_from_root(root_name: str) -> DatasetInfo | None:
        for ds in Datasets.all_datasets():
            if ds.root == root_name:
                return ds

        return None

    @staticmethod
    def all_roots() -> list[str]:
        return [ds.root for ds in Datasets.all_datasets()]

    # ---- Datasets ---- #

    FOUNTAIN = DatasetInfo(
        root="fountain-p11",
        image_ids=11,

        camera_directory="cameras",
        image_directory="images",
        calibration_point_directory=None,

        camera_format="{:04}.png.camera",
        image_format="{:04}.png",
        calibration_point_format=None,

        image_width=3072, image_height=2048,
        min_depth=0.5, max_depth=25.,

        ground_truth="fountain.ply"
    )

    HERZJEZU = DatasetInfo(
        root="herzjesu_dense",
        image_ids=8,

        camera_directory="cameras",
        image_directory="images",
        calibration_point_directory=None,

        camera_format="{:04}.png.camera",
        image_format="{:04}.png",
        calibration_point_format=None,

        image_width=3072, image_height=2048,
        min_depth=0.5, max_depth=25.,

        ground_truth="herzjesu.ply"
    )

    HERZJEZU_LARGE = DatasetInfo(
        root="herzjesu_dense_large",
        image_ids=25,

        camera_directory="cameras",
        image_directory="images",
        calibration_point_directory=None,

        camera_format="{:04}.png.camera",
        image_format="{:04}.png",
        calibration_point_format=None,

        image_width=3072, image_height=2048,
        min_depth=0.5, max_depth=25.,

        ground_truth=None
    )

    CASTLE_ENTRY_DENSE = DatasetInfo(
        root="castle_entry_dense",
        image_ids=10,

        camera_directory="cameras",
        image_directory="images",
        calibration_point_directory=None,

        camera_format="{:04}.png.camera",
        image_format="{:04}.png",
        calibration_point_format=None,

        image_width=3072, image_height=2048,
        min_depth=0.5, max_depth=25.,

        ground_truth=None
    )

    CASTLE_DENSE = DatasetInfo(
        root="castle_dense",
        image_ids=19,

        camera_directory="cameras",
        image_directory="images",
        calibration_point_directory=None,

        camera_format="{:04}.png.camera",
        image_format="{:04}.png",
        calibration_point_format=None,

        image_width=3072, image_height=2048,
        min_depth=0.5, max_depth=25.,

        ground_truth=None
    )

    CASTLE_DENSE_LARGE = DatasetInfo(
        root="castle_dense_large",
        image_ids=30,

        camera_directory="cameras",
        image_directory="images",
        calibration_point_directory=None,

        camera_format="{:04}.png.camera",
        image_format="{:04}.png",
        calibration_point_format=None,

        image_width=3072, image_height=2048,
        min_depth=0.5, max_depth=40.,

        ground_truth=None
    )

    BLENDER_SCENE = DatasetInfo(
        root="home_made",
        image_ids=9,

        camera_directory="cameras",
        image_directory="images",
        calibration_point_directory=None,

        camera_format="Camera.{:04}.camera",
        image_format="{:04}.png",
        calibration_point_format=None,

        image_width=2048,
        image_height=2048,

        min_depth=0.5, max_depth=25.,

        ground_truth="Suzanne.ply"
    )