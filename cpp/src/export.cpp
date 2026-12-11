#include "daisy_descriptor/FastDaisySampler.hpp"

#include <nanobind/nanobind.h>
// #include <nanobind_xtensor/nanobind_xtensor.hpp>
#include <pytensor_nanobind.hpp>

#include <array>

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_emvs_module, m) {
    // m.def("test_print_ndarray", &test_print_ndarray);
    // m.def("add", &add, "a"_a, "b"_a);

    nb::class_<DaisyParameters>(m, "DaisyParameters")
        .def("__init__", [](DaisyParameters * t, float R, size_t Q, size_t T, size_t H) {
            new (t) DaisyParameters { R, Q, T, H };
        }, "R"_a = 8, "Q"_a = 2, "T"_a = 4, "H"_a = 4)

        .def_rw("R", &DaisyParameters::R)
        .def_rw("Q", &DaisyParameters::Q)
        .def_rw("T", &DaisyParameters::T)
        .def_rw("H", &DaisyParameters::H)

        .def("scale", &DaisyParameters::scale, "s"_a)
    ;

    nb::class_<FastDaisySampler>(m, "FastDaisySampler")
        .def("__init__", [](FastDaisySampler * t, DaisyParameters params, const xt::nanobind::pytensor<double, 4> &maps) {
            new (t) FastDaisySampler(params, xt::xtensor<double, 4>(maps));
        })

        .def("get_descriptor_at_point", [](FastDaisySampler &self, size_t x, size_t y, double angle) {
            return xt::nanobind::pytensor<double, 1>(self.getDescriptorAtPoint(x, y, angle));
        }, "x"_a, "y"_a, "angle"_a)

        .def("get_descriptors_at_points", [](FastDaisySampler &self, const xt::nanobind::pytensor<size_t, 2> &points, double angle) {
            return xt::nanobind::pytensor<double, 2>(self.getDescriptorsAtPoints(xt::xtensor<size_t, 2>(points), angle));
        }, "points"_a, "angle"_a)
    ;



    m.def("inspect", [](const xt::nanobind::pytensor<double, 2> &a) {
        printf("Array data pointer : %p\n", a.data());
        printf("Array dimension : %zu\n", a.dimension());
        for (size_t i = 0; i < a.dimension(); ++i) {
            printf("Array dimension [%zu] : %zu\n", i, a.shape(i));
            printf("Array stride    [%zu] : %zd\n", i, a.strides()[i]);
        }
        // printf("Device ID = %u (cpu=%i, cuda=%i)\n", a.device_id(),
        //     int(a.device_type() == nb::device::cpu::value),
        //     int(a.device_type() == nb::device::cuda::value)
        // );
        // printf("Array dtype: int16=%i, uint32=%i, float32=%i\n",
        //     a.dtype() == nb::dtype<int16_t>(),
        //     a.dtype() == nb::dtype<uint32_t>(),
        //     a.dtype() == nb::dtype<float>()
        // );
        // printf(a.shape())

    });
}
