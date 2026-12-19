#include "XDepthEstimator.hpp"

#include "common_types.hpp"
#include "xtensor_op.hpp"

#include <xtensor/reducers/xnorm.hpp>
#include <xtensor/misc/xsort.hpp>
#include <xtensor-blas/xlinalg.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

#include <queue>
#include <thread>

/* ---- PRIVATE XDepthEstimator ---- */

double XDepthEstimator::epipolarAngle(size_t y, size_t x, const XCamera &fr, const XCamera &to) const {
    // Project other camera's 3D center to this camera (epipole)
    auto epipole = fr.projectWorldPoints(xt::view(to.C, xt::newaxis(), xt::all()));
    double cx = epipole(0), cy = epipole(1);

    double angle = std::atan2((double)y - cy, (double)x - cx);

    // Keep angle within bounds
    if (angle > M_PI_2) angle -= M_PI;
    else if (angle < -M_PI_2) angle += M_PI;

    return angle;
}

std::optional<std::tuple<double, Vec3>> XDepthEstimator::estimateDepthAt(size_t y, size_t x, double min_depth, double max_depth) const {
    /* ---- 1. Sample and filter ---- */

    UniformSamples samples = sampler.sampleUniformFrom(
        x, y, target_width-1, target_height-1, 
        min_depth, max_depth
    );

    if (samples.n_points < 3) return std::nullopt;

    // Lazy evaluation yippee
    auto f_target_points = samples.image_points;
    auto f_points_3d = samples.points_3d;
    auto f_depths = samples.depths;

    /* ---- 2. Calculate distribution for depths ---- */

    auto ref_angle = epipolarAngle(y, x, *ref_cam, *target_cam);
    auto target_angle = epipolarAngle(f_target_points(0, 0), f_target_points(0, 1), *target_cam, *ref_cam);

    auto ref_descriptor = ref_daisy->getDescriptorAtPoint(x, y, ref_angle);
    auto target_descriptor = target_daisy->getDescriptorsAtPoints(f_target_points, target_angle);

    // This needs to be eval'd since xtensor reducers hate me, but that doesn't matter since 
    // we need to do that for getting the best anyway
    auto distribution = xt::eval(xt::norm_l2(ref_descriptor - target_descriptor, { 1 }));

    /* ---- 3. Get the best depth with NMS, ratio test, and sub-pixel refinement ----*/

    size_t first = xt::argmin(distribution)();
    double best_dist = distribution(first);

    // Non-maximum suppression: exclude samples within the DAISY radius around `first`
    // so adjacent blurred descriptors don't artificially fail Lowe's ratio test
    size_t nms_radius = std::max<size_t>(1, target_daisy->getDescriptorSize() / std::max<size_t>(1, sampler.getResolution()));
    double second_dist = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < samples.n_points; i++) {
        if (i + nms_radius < first || i > first + nms_radius) {
            if (distribution(i) < second_dist) {
                second_dist = distribution(i);
            }
        }
    }

    if (!std::isfinite(second_dist) || second_dist <= 0.0) {
        return std::nullopt;
    }

    // Test if best point is significantly better than the best non-neighboring peak
    if (best_dist / second_dist <= ratio_threshold) {
        double refined_depth = f_depths(first);
        Vec3 refined_pt = xt::row(f_points_3d, first);

        // Parabolic sub-pixel interpolation around `first`
        if (first > 0 && first + 1 < samples.n_points) {
            double d0 = distribution(first - 1);
            double d1 = best_dist;
            double d2 = distribution(first + 1);
            double denom = d0 - 2.0 * d1 + d2;
            if (denom > 1e-12) {
                double offset = std::clamp(0.5 * (d0 - d2) / denom, -0.5, 0.5);
                if (offset >= 0.0) {
                    refined_depth = (1.0 - offset) * f_depths(first) + offset * f_depths(first + 1);
                    refined_pt = (1.0 - offset) * xt::row(f_points_3d, first) + offset * xt::row(f_points_3d, first + 1);
                } else {
                    double w = -offset;
                    refined_depth = (1.0 - w) * f_depths(first) + w * f_depths(first - 1);
                    refined_pt = (1.0 - w) * xt::row(f_points_3d, first) + w * xt::row(f_points_3d, first - 1);
                }
            }
        }

        return std::tuple{ refined_depth, refined_pt };
    } else {
        return std::nullopt;
    }
}

/* ---- PUBLIC XDepthEstimator ---- */

XDepthEstimator::XDepthEstimator(
    const XImagePairParams &pair_params,
    const XDepthEstimationParams &depth_params
) 
    : full_min_depth(depth_params.min_depth), full_max_depth(depth_params.max_depth)
    , sigma(depth_params.sigma), ratio_threshold(depth_params.ratio_threshold)

    , ref_width(pair_params.ref_width), ref_height(pair_params.ref_height)
    , target_width(pair_params.target_width), target_height(pair_params.target_height)
    , ref_cam(std::move(pair_params.ref_cam)), target_cam(std::move(pair_params.target_cam))

    , ref_daisy(std::move(pair_params.ref_daisy)), target_daisy(std::move(pair_params.target_daisy))

    // This is fine since the sampler won't ever destruct before the XDepthEstimator
    , sampler(depth_params.resolution, *ref_cam, *target_cam)
{}

#define SPARSE_X_POINTS 50ul
#define SPARSE_Y_POINTS 50ul

using estimation_job = std::tuple<size_t, size_t, double, double>;

xt::xtensor<double, 2> XDepthEstimator::estimateDepth() {
    xt::xtensor<double, 2> depths = xt::zeros<double>({ ref_height, ref_width });
    xt::xtensor<double, 3> points_3d = xt::empty<double>({ ref_height, ref_width, 3ul });

    /* ---- 1. Initialize sparse jobs ---- */

    const size_t Y_SPARSE = ref_height / SPARSE_Y_POINTS;
    const size_t X_SPARSE = ref_width / SPARSE_X_POINTS;

    std::queue<estimation_job> jobs;

    for (size_t y = Y_SPARSE; y < ref_height - Y_SPARSE; y += Y_SPARSE) {
        for (size_t x = X_SPARSE; x < ref_width - X_SPARSE; x += X_SPARSE) {
            jobs.emplace(y, x, full_min_depth, full_max_depth);
        }
    }

    /* ---- 2. Calculate depths while jobs still exist ---- */

    size_t job_n = 0;

    while (!jobs.empty()) {
        // std::cout << jobs.size() << '\n';
        auto [y, x, min_depth, max_depth] = jobs.front();
        jobs.pop();

        // If point was filled in by a job ahead in the queue, skip
        if (depths(y, x) != 0) continue;

        if (++job_n % 100000 == 0) {
            std::cout << "    Processed " << job_n << " points\n";
        }

        auto estimate = estimateDepthAt(y, x, min_depth, max_depth);

        if (estimate.has_value()) {
            auto &[depth, point_3d] = estimate.value();

            depths(y, x) = depth;
            xt::view(points_3d, y, x, xt::all()) = point_3d;

            double new_min_depth = std::max(depth - 2.5, min_depth);
            double new_max_depth = std::min(depth + 2.5, max_depth);

            if (y > 0 && depths(y-1, x) == 0.) 
                jobs.emplace(y-1, x, new_min_depth, new_max_depth);
            if (y < ref_height-1 && depths(y+1, x) == 0.) 
                jobs.emplace(y+1, x, new_min_depth, new_max_depth);
            if (x > 0 && depths(y, x-1) == 0.) 
                jobs.emplace(y, x-1, new_min_depth, new_max_depth);
            if (x < ref_width-1 && depths(y, x+1) == 0.) 
                jobs.emplace(y, x+1, new_min_depth, new_max_depth);
        } else {
            depths(y, x) = -1.;
        }
    }

    /* ---- 3. Gather all calculated 3D points ---- */

    return xtop::selectRows(points_3d, depths > 0.);
}