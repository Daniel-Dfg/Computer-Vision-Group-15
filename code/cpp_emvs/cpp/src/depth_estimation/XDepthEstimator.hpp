#pragma once

#include "./NonUniformSpaceSampler.hpp"

#include "XFastDaisySampler.hpp"
#include "XCamera.hpp"

#include <xtensor/views/xindex_view.hpp>
#include <xtensor/containers/xtensor.hpp>

#include <vector>
#include <memory>

/**
 * @brief XDepthEstimator parameters relating to the images being processed
 */
struct XImagePairParams {
    size_t ref_width, ref_height, target_width, target_height;

    std::shared_ptr<XCamera> ref_cam, target_cam;
    std::shared_ptr<XFastDaisySampler> ref_daisy, target_daisy;
};

/**
 * @brief XDepthEstimator parameters relating to the depth estimation itself
 */
struct XDepthEstimationParams {
    size_t resolution;
    double min_depth, max_depth;
    double sigma;
    double ratio_threshold;
};

/**
 * @brief Class handling depth estimation of a reference image based on a paired target image.
 */
class XDepthEstimator {
    const double full_min_depth, full_max_depth;
    const double sigma, ratio_threshold;
    
    const size_t ref_width, ref_height, target_width, target_height;
    const std::shared_ptr<XCamera> ref_cam, target_cam;
    const std::shared_ptr<XFastDaisySampler> ref_daisy, target_daisy;

    const NonUniformSpaceSampler sampler;
    
    double epipolarAngle(size_t y, size_t x, const XCamera &fr, const XCamera &to) const;

    struct FilteredSamples {
        xt::xtensor<size_t, 2> target_points;
        xt::xtensor<double, 3> points_3d;
        xt::xtensor<double, 1> depths;
    };
    
    std::optional<std::tuple<double, Vec3>> estimateDepthAt(
        size_t y, size_t x, 
        double min_depth, double max_depth
    ) const;

public:
    XDepthEstimator(
        const XImagePairParams &pair_params,
        const XDepthEstimationParams &depth_params
    );
    ~XDepthEstimator() = default;

    /**
     * @brief Estimates depth for the entire ref image based on the target image.
     * 
     * @return `xt::xtensor<double, 2>` of found 3D points
     */
    xt::xtensor<double, 2> estimateDepth();
};