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
    BRUSSEL = DatasetInfo(
        root="brussel",
        image_ids=[0, 1, 4],

        camera_directory=".",
        image_directory=".",
        calibration_point_directory=".",

        camera_format="rdimage.{:03}.ppm.camera",
        image_format="rdimage.{:03}.ppm",
        calibration_point_format="rdimage.{:03}.ppm.3Dpoints",

        image_width=3072, image_height=2048,
        min_depth=0.5, max_depth=25.
    )
    RATHAUS = DatasetInfo(
        root="rathaus",
        image_ids=7,

        camera_directory=".",
        image_directory=".",
        calibration_point_directory=".",

        camera_format="rdimage.{:03}.ppm.camera",
        image_format="rdimage.{:03}.ppm",
        calibration_point_format="rdimage.{:03}.ppm.3Dpoints",

        image_width=3072, image_height=2048,
        min_depth=0.5, max_depth=150.
    )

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
        min_depth=0.5, max_depth=25.  # Arbitrary values estimated visually, in meters
        # min_depth=15., max_depth=20.  # Arbitrary values estimated visually, in meters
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
        min_depth=2., max_depth=45.  # Arbitrary values estimated visually, in meters
    )

    BLENDER_SCENE = DatasetInfo(
        root="home_made",
        image_ids=5,

        camera_directory="cameras",
        image_directory="images",
        calibration_point_directory=None,

        camera_format="Camera.{:04}.camera",
        image_format="{:04}.png",
        calibration_point_format=None,

        image_width=1024,
        image_height=1024,

        # min_depth=3,
        # max_depth=8
        min_depth=0.5,
        max_depth=25.
    )