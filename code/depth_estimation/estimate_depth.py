try:
    import cpp_emvs as ce
except ImportError:
    ce = None  # type: ignore[assignment]

from image.image_data import ImageData
from image.image_pair import ImagePair
from daisy_descriptor.daisy_descriptor import DaisyParameters, DaisyDescriptor

import numpy as np
import numpy.typing as npt

def estimate_depth(
        ref: ImageData, target: ImageData, pair: ImagePair,
        daisy_params: DaisyParameters,
        resolution: int, min_depth: float, max_depth: float,
        sigma: float, ratio_threshold: float
) -> npt.NDArray[np.float64]:
    """_summary_

    Args:
        ref (ImageData): _description_
        target (ImageData): _description_

    Returns:
        npt.NDArray[np.float64]: _description_
    """
    if ce is None:
        raise RuntimeError("Tried to use C++ implementation without compiling")

    ref_daisy = DaisyDescriptor(params=daisy_params.scale(pair.scale_ratio))
    target_daisy = DaisyDescriptor(params=daisy_params)

    # Initialize DAISY descriptors
    ref_daisy.set_image(ref.image)
    target_daisy.set_image(target.image)

    pair_params = ce.XImagePairParams(
        ref.image_width, ref.image_height,
        target.image_width, target.image_height,
        ref.camera.to_XCamera(), target.camera.to_XCamera(),
        ref_daisy.to_XFastDaisySampler(), target_daisy.to_XFastDaisySampler()
    )
    depth_params = ce.XDepthEstimationParams(
        resolution, min_depth, max_depth,
        sigma, ratio_threshold
    )

    depth_estimator = ce.XDepthEstimator(pair_params, depth_params)

    return depth_estimator.estimate_depth()
