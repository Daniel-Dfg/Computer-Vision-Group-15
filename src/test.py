from cpp_emvs import DaisyParameters as d, inspect, FastDaisySampler

from image.dataset import Datasets
from image.image_loader import load_images_from_dataset
from image.image_pairer import ImagePairer
from daisy_descriptor.daisy_descriptor import DaisyDescriptor, DaisyParameters
# from cpp.emvs_module import test_print_ndarray, add

if __name__ == "__main__":
    import numpy as np

    ds = Datasets.BLENDER_SCENE
    
    ims = load_images_from_dataset(ds)
    p = ImagePairer(MIN_DEPTH=ds.min_depth, MAX_DEPTH=ds.max_depth)
    pairs = p.pair(ims)

    pair = pairs[0]
    im1 = ims[id1:=pair.ref_id]
    im2 = ims[id2:=pair.target_id]

    desc = DaisyDescriptor(DaisyParameters())

    desc.set_image(im1.image)

    cppd = FastDaisySampler(d(), desc._convolved_orientations)

    print(cppd.get_descriptor_at_point(500, 500, np.pi/4))

    pts = np.array([
        [300, 310],
        [400, 410],
        [500, 510],
        [600, 610],
        [700, 710],
        [800, 810],
    ])

    r1 = cppd.get_descriptors_at_points(pts, 0.)
    r2 = desc.get_descriptors_at_points(pts)

    print(np.sum(r1-r2))

    # desc.set_descriptor_rotation(np.pi/4)
    # print(desc.get_descriptor_at_point(500, 500))

    # print(add(1, 3))
    # # print(add(1, 2))
    # test_print_ndarray()

    # a = DaisyParameters()
    # print(a)

    # d = DaisyDescriptor(a)

    # a = np.array([
    #     [1., 2., 3.],
    #     [4., 5., 6.],
    #     [7., 8., 9.],
    # ])

    # inspect(a)

    # import os
    # print(os.path.dirname(os.path.abspath(__file__)))