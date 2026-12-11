#pragma once

#include "common_types.hpp"

struct XCamera final {
    const Mat3 K, R;
    const Vec3 t;
    const Vec3 distortion_coeffs;

    const Mat3 C;
    const Vec2 principal_point;
    const Vec3 principal_ray_direction;
    const Mat3 inv_K;

    XCamera(const Mat3 K, const Mat3 R, const Vec3 t, const Vec3 distortion_coeffs, bool c2w);
    ~XCamera() = default;

private:
    // Delegating constructor, C++ is a joy
    XCamera(const Mat3 K, const Mat3 R, const Vec3 t, const Vec3 w2c_C, const Vec3 distortion_coeffs, bool c2w);
};