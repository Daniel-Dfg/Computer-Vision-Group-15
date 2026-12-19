#include "NonUniformSpaceSampler.hpp"

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/containers/xfixed.hpp>
#include <xtensor/containers/xadapt.hpp>
#include <xtensor-blas/xlinalg.hpp>

#include <vector>
#include <array>
#include <cmath>

using xt::linalg::dot;

/* ---- PRIVATE NonUniformSpaceSampler ---- */

double NonUniformSpaceSampler::computeDiscretizationStep(
    double u, double v, double w, 
    const Vec3 &a, 
    double du, double dv
) const {
    // Choose the axis with larger epipolar step to avoid 0/0 on vertical/horizontal lines
    if (std::abs(du) > std::abs(dv)) {
        return (w * r * du) / (a(0) - a(2) * (u + r * du));
    } else {
        return (w * r * dv) / (a(1) - a(2) * (v + r * dv));
    }
}

/* ---- PUBLIC NonUniformSpaceSampler ---- */

NonUniformSpaceSampler::NonUniformSpaceSampler(size_t r, const XCamera &ref, const XCamera &target)
    : r(r), ref(ref), target(target)
{}

UniformSamples NonUniformSpaceSampler::sampleUniformFrom(
    size_t x, size_t y, size_t max_x, size_t max_y, 
    double min_depth, double max_depth
) const {
    std::vector<size_t> image_points;
    std::vector<double> points_3d;
    std::vector<double> depths;
    std::vector<double> discretization_errors;

    // Homogenous point
    const Vec3 h_point = { (double)x, (double)y, 1. };

    // Let's call the ray backprojected from (x, y) on camera ref: X

    // This is the direction of X, projected onto camera target
    const Vec3 backproject = dot(xt::transpose(ref.R), dot(ref.inv_K, h_point));
    const Vec3 a = dot(target.K, dot(target.R, backproject));

    // This is the origin of X, projected onto camera target
    const Vec3 b = dot(target.K, dot(target.R, (ref.C - target.C)));

    // Clip [min_depth, max_depth] to the portion strictly in front of the target camera (w > EPSILON)
    double w_min = min_depth * a(2) + b(2);
    double w_max = max_depth * a(2) + b(2);
    if (w_min <= EPSILON && w_max <= EPSILON) {
        return UniformSamples{ 0, xt::empty<size_t>({0, 2}), xt::empty<double>({0, 3}), xt::empty<double>({0}), xt::empty<double>({0}) };
    }
    if (w_min <= EPSILON && a(2) > EPSILON) {
        min_depth = (EPSILON - b(2)) / a(2);
        w_min = min_depth * a(2) + b(2);
    } else if (w_max <= EPSILON && a(2) < -EPSILON) {
        max_depth = (EPSILON - b(2)) / a(2);
        w_max = max_depth * a(2) + b(2);
    }
    if (min_depth >= max_depth) {
        return UniformSamples{ 0, xt::empty<size_t>({0, 2}), xt::empty<double>({0, 3}), xt::empty<double>({0}), xt::empty<double>({0}) };
    }
    
    // Projection of the min depth point onto target
    double u_min = (min_depth * a(0) + b(0)) / w_min;
    double v_min = (min_depth * a(1) + b(1)) / w_min;
    // Projection of the max depth point onto target
    double u_max = (max_depth * a(0) + b(0)) / w_max;
    double v_max = (max_depth * a(1) + b(1)) / w_max;

    // Length of the target epipolar line between the min and max depth points
    double dl = std::sqrt((u_max - u_min) * (u_max - u_min) + (v_max - v_min) * (v_max - v_min));
    if (dl <= EPSILON) {
        return UniformSamples{ 0, xt::empty<size_t>({0, 2}), xt::empty<double>({0, 3}), xt::empty<double>({0}), xt::empty<double>({0}) };
    }
    // Unit step along target epipolar line
    double du = (u_max - u_min) / dl;
    double dv = (v_max - v_min) / dl;

    double w = w_min;
    double depth = min_depth;
    double u = u_min, v = v_min;

    while (depth < max_depth) {
        // Backproject ref point (x, y) to the current depth
        const Vec3 X = depth * backproject + ref.C;
        
        // Calculate the depth step needed to advance uniformly along target
        double delta_depth = computeDiscretizationStep(u, v, w, a, du, dv);
        if (!std::isfinite(delta_depth) || delta_depth <= EPSILON) break;

        // Save the point if it's within valid coordinates on target
        if (u >= -EPSILON && v >= -EPSILON && u <= max_x + EPSILON && v <= max_y + EPSILON) {
            image_points.insert(image_points.end(), { (size_t)std::round(v), (size_t)std::round(u) });
            points_3d.insert(points_3d.end(), { X(0), X(1), X(2) });
            depths.push_back(depth);

            double rel_discretization_error = depth > 0. ? std::abs(delta_depth) / depth : 0.;
            discretization_errors.push_back(rel_discretization_error);
        }

        depth += delta_depth;
        u += r * du;
        v += r * dv;
        w = depth * a(2) + b(2);
    }

    return UniformSamples {
        depths.size(),
        
        xt::adapt(image_points, std::array<size_t, 2>{image_points.size() / 2, 2}),
        xt::adapt(points_3d, std::array<size_t, 2>{points_3d.size() / 3, 3}),
        xt::adapt(depths),
        xt::adapt(discretization_errors)
    };
}