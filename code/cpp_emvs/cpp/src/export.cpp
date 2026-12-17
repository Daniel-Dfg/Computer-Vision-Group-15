#include "camera/XCamera.hpp"
#include "daisy_descriptor/XFastDaisySampler.hpp"
#include "depth_estimation/XDepthEstimator.hpp"
#include "point/XPointCloud.hpp"
#include "consistency_filter/XConsistencyFilter.hpp"
#include "accuracy/xcalculate_error.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/optional.h>

#include <pytensor_nanobind.hpp>

#include <xtensor/containers/xfixed.hpp>

// #include <xtensor/

#include <array>
// #include <tuple>

namespace nb = nanobind;

using namespace nb::literals;
using xt::nanobind::pytensor;

using PyD2 = pytensor<double, 2>;
using PyD1 = pytensor<double, 1>;

void export_camera(nb::module_ &m) {
    nb::class_<XCamera>(m, "XCamera")
        .def("__init__", [](XCamera * self, 
            const PyD2 &K, const PyD2 &R, const PyD1 &t, const PyD1 &C,
            const std::array<double, 3> distortion_coeffs
        ) {
            new (self) XCamera {
                Mat3(K), Mat3(R), Vec3(t), Vec3(C),
                std::move(distortion_coeffs)
            };
        }, "K"_a, "R"_a, "t"_a, "C"_a, "distortion_coeffs"_a)
    ;
}

void export_daisy(nb::module_ &m) {
    nb::class_<XDaisyParameters>(m, "XDaisyParameters")
        .def("__init__", [](XDaisyParameters * self, float R, size_t Q, size_t T, size_t H) {
            new (self) XDaisyParameters { R, Q, T, H };
        }, "R"_a = 8, "Q"_a = 2, "T"_a = 4, "H"_a = 4)

        .def_rw("R", &XDaisyParameters::R)
        .def_rw("Q", &XDaisyParameters::Q)
        .def_rw("T", &XDaisyParameters::T)
        .def_rw("H", &XDaisyParameters::H)

        .def("scale", &XDaisyParameters::scale, "s"_a)
    ;

    nb::class_<XFastDaisySampler>(m, "XFastDaisySampler")
        .def("__init__", [](XFastDaisySampler * t, XDaisyParameters params, const pytensor<double, 4> &maps) {
            new (t) XFastDaisySampler(params, xt::xtensor<double, 4>(maps));
        }, "params"_a, "maps"_a)

        // For testing

        // .def("get_descriptor_at_point", [](XFastDaisySampler &self, size_t x, size_t y, double angle) {
        //     return xt::nanobind::pytensor<double, 1>(self.getDescriptorAtPoint(x, y, angle));
        // }, "x"_a, "y"_a, "angle"_a)

        // .def("get_descriptors_at_points", [](XFastDaisySampler &self, const pytensor<size_t, 2> &points, double angle) {
        //     return xt::nanobind::pytensor<double, 2>(self.getDescriptorsAtPoints(xt::xtensor<size_t, 2>(points), angle));
        // }, "points"_a, "angle"_a)
    ;
}

void export_depth_estimator(nb::module_ &m) {
    nb::class_<XImagePairParams>(m, "XImagePairParams")
        .def(nb::init<
            size_t, size_t, size_t, size_t, 
            const std::shared_ptr<XCamera>, const std::shared_ptr<XCamera>,
            const std::shared_ptr<XFastDaisySampler>, const std::shared_ptr<XFastDaisySampler>
        >(), 
            "ref_width"_a, "ref_height"_a, "target_width"_a, "target_height"_a,
            "ref_cam"_a, "target_cam"_a, "ref_daisy"_a, "target_daisy"_a
        )
    
        .def_rw("ref_width", &XImagePairParams::ref_width)
        .def_rw("ref_height", &XImagePairParams::ref_height)
        .def_rw("target_width", &XImagePairParams::target_width)
        .def_rw("target_height", &XImagePairParams::target_height)

        .def_rw("ref_cam", &XImagePairParams::ref_cam)
        .def_rw("target_cam", &XImagePairParams::target_cam)

        .def_rw("ref_daisy", &XImagePairParams::ref_daisy)
        .def_rw("target_daisy", &XImagePairParams::target_daisy)
    ;
    nb::class_<XDepthEstimationParams>(m, "XDepthEstimationParams")
        .def(nb::init<
            size_t, double, double, double, double
        >(),
            "resolution"_a, "min_depth"_a, "max_depth"_a,
            "sigma"_a, "ratio_threshold"_a
        )
    
        .def_rw("resolution", &XDepthEstimationParams::resolution)

        .def_rw("min_depth", &XDepthEstimationParams::min_depth)
        .def_rw("max_depth", &XDepthEstimationParams::max_depth)

        .def_rw("sigma", &XDepthEstimationParams::sigma)
        .def_rw("ratio_threshold", &XDepthEstimationParams::ratio_threshold)
    ;

    nb::class_<XDepthEstimator>(m, "XDepthEstimator")
        .def(nb::init<const XImagePairParams &, const XDepthEstimationParams &>(),
            "image_pair_params"_a, "depth_estimation_params"_a
        )

        .def("estimate_depth", [](XDepthEstimator &self) {
            return PyD2(self.estimateDepth());
        })
    ;
}

void export_point_cloud(nb::module_ &m) {
    nb::class_<XPointCloud>(m, "XPointCloud")
        .def("__init__", [](XPointCloud * t,
            const PyD2 &points,
            const PyD1 *precision_scores
        ) {
            new (t) XPointCloud {
                xt::xtensor<double, 2>(points), 
                std::make_shared<xt::xtensor<double, 1>>(*precision_scores)
            };
        }, "points"_a, "precision_scores"_a.none())

        .def_rw("points", &XPointCloud::points)
        .def_prop_ro("precision_scores", [](const XPointCloud & self) -> std::optional<PyD1> {
            if (self.precision_scores != nullptr)
                return PyD1(*self.precision_scores);
            else
                return std::nullopt;
        }, nb::rv_policy::reference)
    ;
}

void export_consistency_filter(nb::module_ &m) {
    nb::class_<XConsistencyFilter>(m, "XConsistencyFilter")
        .def(nb::init<size_t, double>(), "min_consistent_views"_a, "tolerance_thresh"_a)

        .def("filter", &XConsistencyFilter::filter, "point_clouds"_a, "cameras"_a, "closest_neighbors"_a)
    ;
}

void export_accuracy(nb::module_ &m) {
    m.def("xcalculate_error", [](
        const std::vector<const XCamera> &cameras,
        const XPointCloud &point_cloud, const PyD2 &ground_truth
    ) {
        auto res = xcalculate_error(
            cameras, point_cloud, xt::xtensor<double, 2>(ground_truth)
        );

        return PyD1(res);
    }, "cameras"_a, "point_cloud"_a, "ground_truth"_a);
}

NB_MODULE(_emvs_module, m) {
    export_camera(m);
    export_daisy(m);
    export_depth_estimator(m);
    export_point_cloud(m);
    export_consistency_filter(m);
    export_accuracy(m);

    // Testing

    m.def("inspect", [](
        size_t y, size_t x, const XCamera &ref, const XCamera &target
        // const PyD2 &K
        // ,const PyD2 &R
        // ,const PyD1 &C
        // ,const std::array<double, 3> distortion_coeffs
    ) {
        NonUniformSpaceSampler s(8, ref, target);

        UniformSamples res = s.sampleUniformFrom(x, y, 1024, 1024, 0.5, 25.);

        return pytensor<size_t, 2>(res.image_points);

        // printf("Validated!\n");
    });
}
