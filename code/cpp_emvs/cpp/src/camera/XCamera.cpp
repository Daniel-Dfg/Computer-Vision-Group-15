#include "XCamera.hpp"

#include <xtensor/misc/xmanipulation.hpp>

#include <xtensor-blas/xlinalg.hpp>

using namespace xt::placeholders;

using xt::linalg::dot;

/* ---- PRIVATE XCamera ---- */

XCamera::XCamera(const Mat3 K, const Mat3 R, const Vec3 t, const Vec3 w2c_C, const std::array<double, 3> distortion_coeffs, bool c2w)
    : K(K), R(c2w ? xt::transpose(R) : R)
    , t(c2w ? w2c_C : t), C(c2w ? t : w2c_C)
    , distortion_coeffs(distortion_coeffs)
    , principal_point(xt::view(K, xt::range(_, 2), 2))
    , principal_ray_direction(xt::row(R, 2))
    , inv_K(xt::linalg::inv(K))
{}

xt::xtensor<double, 1> XCamera::radialDistortionFactor(auto normalized_points) const {
    // Constantly force evaluation for these two, no laziness here
    xt::xtensor<double, 1> r2 = xt::sum(xt::square(normalized_points), 1);
    xt::xtensor<double, 1> distortion_factor = xt::ones_like(r2);

    for (const double &k : distortion_coeffs) {
        distortion_factor += k * r2;
        r2 *= r2;
    }

    return distortion_factor;
}

/* ---- PUBLIC XCamera ---- */

// XCamera::XCamera(const Mat3 K, const Mat3 R, const Vec3 t, const std::array<double, 3> distortion_coeffs, bool c2w)
//     : XCamera(K, R, t, xt::linalg::dot(-xt::transpose(R), t), distortion_coeffs, c2w)
// {}
XCamera::XCamera(const Mat3 K, const Mat3 R, const Vec3 t, const Vec3 C, const std::array<double, 3> distortion_coeffs)
    : K(K), R(R), t(t), C(C)
    , distortion_coeffs(distortion_coeffs)
    , principal_point(xt::view(K, xt::range(_, 2), 2))
    , principal_ray_direction(xt::row(R, 2))
    , inv_K(xt::linalg::inv(K))
{}

xt::xtensor<double, 2> XCamera::worldPointsToCameraSpace(const xt::xtensor<double, 2> &points) const {
    return xt::transpose(dot(R, xt::transpose(points))) + t;
}

xt::xtensor<double, 2> XCamera::projectCameraPoints(const xt::xtensor<double, 2> &points) const {
    // printf("1\n");
    auto normalized = xt::eval(points / xt::view(xt::col(points, 2), xt::all(), xt::newaxis()));

    // Compute radial distortion using 2D normalized coordinates (x_n, y_n), not 3D camera points
    auto normalized_2d = xt::view(normalized, xt::all(), xt::range(0, 2));
    auto radial_dist_factor = xt::view(radialDistortionFactor(normalized_2d), xt::all(), xt::newaxis());
    // printf("3\n");
    // Unimplemented
    auto tangential_dist_factor = xt::zeros_like(radial_dist_factor);
    // printf("4\n");

    auto distorted = normalized * radial_dist_factor + tangential_dist_factor;
    // printf("5\n");

    return xt::transpose(dot(K, xt::transpose(distorted)));
}

xt::xtensor<double, 2> XCamera::projectWorldPoints(const xt::xtensor<double, 2> &points) const {
    auto cam_points = xt::transpose(dot(R, xt::transpose(points))) + t;

    return projectCameraPoints(cam_points);
}
