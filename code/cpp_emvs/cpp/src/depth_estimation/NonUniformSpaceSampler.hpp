#pragma once

// #include "src/camera/XCamera.hpp"
// #include "camera/XCamera.hpp"
#include "XCamera.hpp"
#include "common_types.hpp"

#include <xtensor/containers/xtensor.hpp>

struct UniformSamples {
    size_t n_points;

    xt::xtensor<size_t, 2> image_points;
    xt::xtensor<double, 2> points_3d;
    xt::xtensor<double, 1> depths;
    xt::xtensor<double, 1> discretization_errors;
};

/**
 * @brief Sampler for uniform sampling along target image epipolar lines
 */
class NonUniformSpaceSampler {
    const size_t r;
    const XCamera &ref;
    const XCamera &target;

    double computeDiscretizationStep(
        double u, double v, double w, 
        const Vec3 &a, 
        double du, double dv
    ) const;

public:
    NonUniformSpaceSampler(size_t r, const XCamera &ref, const XCamera &target);
    ~NonUniformSpaceSampler() = default;

    /**
     * @brief Gets uniformly spaced samples on the target image along the backprojection
     * of a given 2D image point on the ref image.
     * 
     * @param x x-coordinate of the ref point
     * @param y y-coordinate of the ref point
     * @param max_x maximum target x-coordinate to sample
     * @param max_y maximum target y-coordinate to sample
     * @param min_depth minimum depth from the ref camera to sample
     * @param max_depth maximum depth from the ref camera to sample
     * 
     * @return `UniformSamples` containing target image points, 3D points, depths, and discretization errors
     */
    UniformSamples sampleUniformFrom(
        size_t x, size_t y, size_t max_x, size_t max_y, 
        double min_depth, double max_depth
    ) const;
};