#include "XCamera.hpp"

#include <xtensor/misc/xmanipulation.hpp>

#include <xtensor-blas/xlinalg.hpp>

using namespace xt::placeholders;

/* ---- PRIVATE XCamera ---- */

XCamera::XCamera(const Mat3 K, const Mat3 R, const Vec3 t, const Vec3 w2c_C, const Vec3 distortion_coeffs, bool c2w)
    : K(K), R(c2w ? xt::transpose(R) : R)
    , t(c2w ? w2c_C : t), C(c2w ? t : w2c_C)
    , distortion_coeffs(distortion_coeffs)
    , principal_point(xt::view(K, xt::range(_, 2), 2))
    , principal_ray_direction(xt::row(R, 2))
    , inv_K(xt::linalg::inv(K))
{}

/* ---- PUBLIC XCamera ---- */

XCamera::XCamera(const Mat3 K, const Mat3 R, const Vec3 t, const Vec3 distortion_coeffs, bool c2w)
    : XCamera(K, R, t, xt::linalg::dot(-xt::transpose(R), t), distortion_coeffs, c2w)
{}

