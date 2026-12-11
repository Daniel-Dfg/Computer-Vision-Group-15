#pragma once

// #include "src/camera/XCamera.hpp"
// #include "camera/XCamera.hpp"
#include "XCamera.hpp"
#include "common_types.hpp"

#include <xtensor/containers/xtensor.hpp>

struct UniformSamples {
    xt::xtensor<size_t, 2> image_points;
    xt::xtensor<double, 2> points_3d;
    xt::xtensor<double, 1> depths;
    xt::xtensor<double, 1> discretization_errors;
};

class NonUniformSpaceSampler {
    const size_t r;
    const XCamera &ref;
    const XCamera &target;

    double computeDiscretizationStep(
        double u, double v, double w, 
        const Vec3 &a, 
        double du, double dv
    );

public:
    NonUniformSpaceSampler(size_t r, const XCamera &ref, const XCamera &target);
    ~NonUniformSpaceSampler() = default;

    UniformSamples sampleUniformFrom(size_t x, size_t y, double min_depth, double max_depth);
};