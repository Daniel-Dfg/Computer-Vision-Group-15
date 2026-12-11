#pragma once

#include <xtensor/containers/xtensor.hpp>

#include <ostream>

struct DaisyParameters {
    double R = 8;
    size_t Q = 2;
    size_t T = 4;
    size_t H = 4;

    DaisyParameters scale(double s) {
        return { R*s, Q, T, H };
    }
};

std::ostream& operator<<(std::ostream& os, const DaisyParameters &d);

// using Image = nb::ndarray<uint8_t, nb::shape<-1, -1, 3>, nb::device::cpu>;

/**
 * @brief Class that samples from a pre-calculated set of DAISY orientation maps
 */
class FastDaisySampler {
    const double R;
    const size_t Q, T, H;

    const size_t descriptor_size;
    
    const size_t grid_point_count;
    const xt::xtensor<int, 2> grid_points;
    xt::xtensor<int, 2> oriented_grid_points;

    // bool initialized = false;
    // size_t im_h, im_w;

    const xt::xtensor<double, 4> maps;

    /**
     * @brief Calculates sampling points relative to descriptor center.
     */
    xt::xtensor<int, 2> calculateGridPoints();

    // xt::xtensor<double, 3> calculateOrientationMaps(const xt::xtensor<std::uint8_t, 2> &image);
    // void calculateConvolvedOrientations(const xt::xtensor<double, 3> &orientation_maps);

    void setDescriptorRotation(double angle);

public:
    FastDaisySampler(const DaisyParameters &param, xt::xtensor<double, 4> maps);
    ~FastDaisySampler() = default;

    // Disable copy
    FastDaisySampler(FastDaisySampler&) = delete;
    void operator=(const FastDaisySampler&) = delete;

    xt::xtensor<double, 1> getDescriptorAtPoint(size_t x, size_t y, double angle);
    xt::xtensor<double, 2> getDescriptorsAtPoints(xt::xtensor<size_t, 2> points, double angle);
};