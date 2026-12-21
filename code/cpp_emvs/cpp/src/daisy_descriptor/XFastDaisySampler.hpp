#pragma once

#include <xtensor/containers/xtensor.hpp>

#include <ostream>

/**
 * @brief Parameters for the DAISY descriptor (see Tola et al. for details)
 */
struct XDaisyParameters {
    double R = 8;  // Descriptor radius
    size_t Q = 2;  // Radius quantization count
    size_t T = 4;  // Angle quantization count
    size_t H = 4;  // Histogram count (number of gradient orientations)

    /**
     * @brief Return a new set of parameters with radius scaled by a given factor
     */
    XDaisyParameters scale(double s) {
        return { R*s, Q, T, H };
    }
};

std::ostream& operator<<(std::ostream& os, const XDaisyParameters &d);

/**
 * @brief Class that samples from a pre-calculated set of DAISY orientation maps.
 */
class XFastDaisySampler {
    const double R;
    const size_t Q, T, H;

    const size_t descriptor_size;
    
    const size_t grid_point_count;
    const xt::xtensor<double, 2> grid_points;
    xt::xtensor<int, 2> oriented_grid_points;

    const xt::xtensor<double, 4> maps;

    /**
     * @brief Calculates sampling points relative to descriptor center.
     */
    xt::xtensor<double, 2> calculateGridPoints();

    /**
     * @brief Sets the rotation of the descriptor.
     * 
     * @param angle angle in radians
     */
    void setDescriptorRotation(double angle);

public:
    XFastDaisySampler(const XDaisyParameters &param, xt::xtensor<double, 4> maps);
    ~XFastDaisySampler() = default;

    // Disable copy
    XFastDaisySampler(XFastDaisySampler&) = delete;
    void operator=(const XFastDaisySampler&) = delete;

    /**
     * @brief Samples the descriptor at the given point, at the given angle.
     */
    xt::xtensor<double, 1> getDescriptorAtPoint(size_t x, size_t y, double angle);
    /**
     * @brief Samples the descriptor at the given set of points, at the given angle.
     */
    xt::xtensor<double, 2> getDescriptorsAtPoints(xt::xtensor<size_t, 2> points, double angle);
};