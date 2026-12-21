#pragma once

#include "common_types.hpp"
#include "xtensor_op.hpp"

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/core/xexpression.hpp>

#include <array>
#include <tuple>

struct XCamera final {
    const Mat3 K, R;
    const Vec3 t, C;
    const std::array<double, 3> distortion_coeffs;

    const Vec2 principal_point;
    const Vec3 principal_ray_direction;
    const Mat3 inv_K;

    XCamera(const Mat3 K, const Mat3 R, const Vec3 t, const Vec3 C, const std::array<double, 3> distortion_coeffs);
    ~XCamera() = default;

    xt::xtensor<double, 2> worldPointsToCameraSpace(const xt::xtensor<double, 2> &points) const;
    
    xt::xtensor<double, 2> projectCameraPoints(const xt::xtensor<double, 2> &points) const;
    xt::xtensor<double, 2> projectWorldPoints(const xt::xtensor<double, 2> &points) const;

    xt::xtensor<double, 2> projectCameraPoints(xt::xtensor<double, 2> &&points) const {
        return projectCameraPoints(points);
    };
    xt::xtensor<double, 2> projectWorldPoints(xt::xtensor<double, 2> &&points) const {
        return projectWorldPoints(points);
    };
    
private:
    // Delegating constructor, C++ is a joy
    XCamera(const Mat3 K, const Mat3 R, const Vec3 t, const Vec3 w2c_C, const std::array<double, 3> distortion_coeffs, bool c2w);
    
    /**
     * @brief Calculate the radial distortion factor for the given points
     */
    xt::xtensor<double, 1> radialDistortionFactor(auto normalized_points) const;
};