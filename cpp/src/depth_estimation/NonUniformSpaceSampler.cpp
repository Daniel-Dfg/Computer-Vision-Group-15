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

const double EPSILON = 1.e-10;

double NonUniformSpaceSampler::computeDiscretizationStep(
    double u, double v, double w, 
    const Vec3 &a, 
    double du, double dv
) {
    if (std::abs(u) > EPSILON) {
        return (w * r * du) / (a(0) - a(2) * (u + r * du));
    } else {
        return (w * r * du) / (a(1) - a(2) * (v + r * dv));
    }
}

/* ---- PUBLIC NonUniformSpaceSampler ---- */

NonUniformSpaceSampler::NonUniformSpaceSampler(size_t r, const XCamera &ref, const XCamera &target)
    : r(r), ref(ref), target(target)
{}

UniformSamples NonUniformSpaceSampler::sampleUniformFrom(size_t x, size_t y, double min_depth, double max_depth) {


    std::vector<size_t> image_points;
    std::vector<double> points_3d;
    std::vector<double> depths;
    std::vector<double> discretization_errors;

    const Vec3 h_point = { (double)x, (double)y, 0. };

    const Vec3 backproject = dot(xt::transpose(ref.R), dot(ref.inv_K, h_point));
    const Vec3 a = dot(target.K, dot(target.R, backproject));

    const Vec3 b = dot(target.K, dot(target.R, (ref.C - target.C)));

    double w_min = min_depth * a(2) + b(2);
    double w_max = max_depth * a(2) + b(2);
    
    double u_min = (min_depth * a(0) + b(0)) / w_min;
    double v_min = (min_depth * a(1) + b(1)) / w_min;

    double u_max = (max_depth * a(0) + b(0)) / w_max;
    double v_max = (max_depth * a(1) + b(1)) / w_max;

    double dl = std::sqrt((u_max - u_min) * (u_max - u_min) + (v_max - v_min) * (v_max - v_min));
    double du = (u_max - u_min) / dl;
    double dv = (v_max - v_min) / dl;

    double w = w_min;
    double depth = min_depth;
    double u = u_min, v = v_min;

    while (depth < max_depth) {
        const Vec3 X = depth * backproject + ref.C;

        // image_points.push_back((size_t)std::round(v));
        // image_points.push_back((size_t)std::round(u));
        image_points.insert(image_points.end(), { (size_t)std::round(v), (size_t)std::round(u) });
        points_3d.insert(points_3d.end(), { X(0), X(1), X(2) });
        depths.push_back(depth);

        double delta_depth = computeDiscretizationStep(u, v, w, a, du, dv);

        double rel_discretization_error = depth > 0. ? std::abs(delta_depth) / depth : 0.;
        discretization_errors.push_back(rel_discretization_error);

        depth += delta_depth;
        u += r * du;
        v += r * dv;
        w = depth * a(2) + b(2);
    }

    return UniformSamples {
        // xt::vstack(xt::xtuple(image_points)),
        // xt::vstack(xt::xtuple(points_3d)),
        xt::adapt(image_points, std::array<size_t, 2>{image_points.size(), 2}),
        xt::adapt(depths, std::array<size_t, 2>{depths.size(), 3}),
        xt::adapt(depths),
        xt::adapt(discretization_errors)
    };
}