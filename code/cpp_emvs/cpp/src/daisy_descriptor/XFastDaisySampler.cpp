#include "XFastDaisySampler.hpp"

#include "common_types.hpp"

#include <xtensor/views/xview.hpp>
#include <xtensor/views/xindex_view.hpp>

#include <xtensor/containers/xfixed.hpp>
#include <xtensor/containers/xadapt.hpp>

#include <xtensor-blas/xlinalg.hpp>

#include <cmath>
#include <iostream>
#include <array>

using namespace xt::placeholders;

/* ---- XDaisyParameters ---- */

std::ostream& operator<<(std::ostream& os, const XDaisyParameters &d) {
    os
        << "XDaisyParameters(R="
        << d.R << ", Q=" << d.Q << ", T=" << d.T << ", H=" << d.H << ")\n";

    return os;
}

/* ---- PRIVATE XFastDaisySampler ---- */

// xt::xtensor<double, 1> _gaussianKernel1D(double sigma, size_t radius) {
//     auto x = xt::arange(-radius, radius+1);

//     // x^2 here is basically ||x' - x||^2 due to how convolution works
//     auto phi_x = xt::exp(-0.5 / sigma / sigma * x * x);
//     return phi_x / xt::sum(phi_x);
// } 



xt::xtensor<double, 2> XFastDaisySampler::calculateGridPoints() {
    // std::cout << grid_points.shape(0) << '\n';
    xt::xtensor<double, 2> points({ grid_point_count, 2 });

    for (size_t rq = 0; rq < Q; rq++) {
        double radius = ((double)rq + 1) / Q * R;

        for (size_t tq = 0; tq < T; tq++) {
            // std::cout << "rq = " << rq << " tq = " << tq << '\n';
            double theta = ((double)tq / T) * 2 * M_PI;

            int pt_n = rq * T + tq + 1;

            points(pt_n, 0) = radius * std::sin(theta);
            points(pt_n, 1) = radius * std::cos(theta);
        }
    }

    return points;
}

// xt::xtensor<double, 3> XFastDaisySampler::calculateOrientationMaps(const xt::xtensor<std::uint8_t, 2> &image) {
//     assert(initialized);

//     xt::xtensor<double, 3> orientation_maps({ H, im_h, im_w });
//     xt::xtensor<double, 2> signed_image = xt::cast<double>(image);

//     xt::xtensor<double, 2> dx = xt::zeros_like(signed_image);
//     xt::xtensor<double, 2> dy = xt::zeros_like(signed_image);

//     xt::view(dx, xt::all(), xt::range(_, -1)) = xt::diff(signed_image, 1, 1);
//     xt::view(dy, xt::range(_, -1), xt::all()) = xt::diff(signed_image, 1, 0);

//     for (size_t hq = 0; hq < H; hq++) {
//         double theta = ((double)hq / H) * 2. * M_PI;

//         auto g = xt::eval(std::cos(theta) * dx + std::sin(theta) * dy);
//         xt::filtration(g, g < 0) = 0.;

//         xt::view(orientation_maps, hq, xt::all(), xt::all()) = g;
//     }

//     return orientation_maps;
// }

// void XFastDaisySampler::calculateConvolvedOrientations(const xt::xtensor<double, 3> &orientation_maps) {
//     assert(initialized);

//     auto convolved = xt::empty<double>({ 
//         Q, H, im_h + descriptor_size * 2ul, im_w + descriptor_size * 2ul
//     });

//     std::vector<double> sigmas(Q);

//     for (size_t rq = 0; rq < Q; rq++) {
//         sigmas[rq] = ((double)rq + 1.) / ((double)Q * 2.) * R;
//     }

//     // auto last_blurred = 
// }

/* ---- PUBLIC XFastDaisySampler ---- */

XFastDaisySampler::XFastDaisySampler(const XDaisyParameters &params, const xt::xtensor<double, 4> maps)
    : R(params.R), Q(params.Q), T(params.T), H(params.H)
    , descriptor_size(std::ceil(R))
    , grid_point_count(params.Q * params.T + 1)
    , grid_points(calculateGridPoints())
    , oriented_grid_points(grid_points)
    , maps(maps)
{
    
}

void XFastDaisySampler::setDescriptorRotation(double angle) {
    // True 2D rotation in (y, x) coordinates: y' = cos(a)*y + sin(a)*x, x' = -sin(a)*y + cos(a)*x
    xt::xtensor_fixed<double, xt::xshape<2, 2>> rotmat {
        { std::cos(angle), std::sin(angle)},
        {-std::sin(angle), std::cos(angle)}
    };

    for (size_t i = 0; i < grid_point_count; i++) {
        auto point = xt::round(xt::linalg::dot(rotmat, xt::row(grid_points, i)));

        xt::row(oriented_grid_points, i) = point;
    }
}

xt::xtensor<double, 1> XFastDaisySampler::getDescriptorAtPoint(size_t x, size_t y, double angle) {
    setDescriptorRotation(angle);

    xt::xtensor<double, 2> descriptor = xt::zeros<double>({ grid_point_count, H });

    // Compute orientation bin shift and linear interpolation weights for `angle`
    double bin_shift = std::fmod(angle / (2.0 * M_PI) * (double)H, (double)H);
    if (bin_shift < 0.0) bin_shift += (double)H;
    size_t b0 = (size_t)std::floor(bin_shift) % H;
    double frac = bin_shift - std::floor(bin_shift);

    auto sample_rotated_hist = [&](size_t rq, size_t gy, size_t gx, auto dst_row) {
        for (size_t hq = 0; hq < H; hq++) {
            size_t idx0 = (hq + b0) % H;
            size_t idx1 = (idx0 + 1) % H;
            dst_row(hq) = (1.0 - frac) * maps(rq, idx0, gy, gx) + frac * maps(rq, idx1, gy, gx);
        }
    };

    UintVec2 offset { y + descriptor_size, x + descriptor_size };
    UintVec2 grid_pos = xt::row(oriented_grid_points, 0) + offset;

    sample_rotated_hist(0, grid_pos(0), grid_pos(1), xt::row(descriptor, 0));

    for (size_t rq = 0; rq < Q; rq++) {
        for (size_t tq = 0; tq < T; tq++) {
            size_t grid_point_index = rq * T + tq + 1;

            xt::view(grid_pos, xt::all()) = xt::row(oriented_grid_points, grid_point_index) + offset;
            sample_rotated_hist(rq, grid_pos(0), grid_pos(1), xt::view(descriptor, grid_point_index, xt::all()));
        }
    }

    auto flat = xt::flatten(descriptor);
    double sum = xt::sum<double>(flat)();

    // Normalize
    if (sum == 0) {
        return flat;
    } else {
        return xt::eval(flat / sum);
    }
}

xt::xtensor<double, 2> XFastDaisySampler::getDescriptorsAtPoints(xt::xtensor<size_t, 2> points, double angle) {
    setDescriptorRotation(angle);

    size_t n_points = points.shape(0);
    xt::xarray<double> descriptors(xt::xarray<double>::shape_type({ n_points, grid_point_count, H }));

    double bin_shift = std::fmod(angle / (2.0 * M_PI) * (double)H, (double)H);
    if (bin_shift < 0.0) bin_shift += (double)H;
    size_t b0 = (size_t)std::floor(bin_shift) % H;
    double frac = bin_shift - std::floor(bin_shift);

    auto sample_rotated_hist = [&](size_t rq, size_t gy, size_t gx, auto dst_row) {
        for (size_t hq = 0; hq < H; hq++) {
            size_t idx0 = (hq + b0) % H;
            size_t idx1 = (idx0 + 1) % H;
            dst_row(hq) = (1.0 - frac) * maps(rq, idx0, gy, gx) + frac * maps(rq, idx1, gy, gx);
        }
    };

    auto offsets = points + descriptor_size;

    xt::xtensor<size_t, 2> grid_pos = xt::row(oriented_grid_points, 0) + offsets;
    
    for (size_t i = 0; i < n_points; i++) {
        sample_rotated_hist(0, grid_pos(i, 0), grid_pos(i, 1), xt::view(descriptors, i, 0, xt::all()));
    }

    for (size_t rq = 0; rq < Q; rq++) {
        for (size_t tq = 0; tq < T; tq++) {
            size_t grid_point_index = rq * T + tq + 1;

            xt::view(grid_pos, xt::all()) = xt::row(oriented_grid_points, grid_point_index) + offsets;

            for (size_t i = 0; i < n_points; i++) {
                sample_rotated_hist(rq, grid_pos(i, 0), grid_pos(i, 1), xt::view(descriptors, i, grid_point_index, xt::all()));
            }
        }
    }

    descriptors.reshape({ n_points, grid_point_count * H });
    
    // Normalize safely (avoid NaN on zero-sum descriptors in flat regions)
    auto sums = xt::eval(xt::sum(descriptors, 1));
    for (size_t i = 0; i < n_points; i++) {
        if (sums(i) > 0.0) {
            xt::view(descriptors, i, xt::all()) /= sums(i);
        }
    }
    return descriptors;
}

// void XFastDaisySampler::setImage(xt::xtensor<std::uint8_t, 2> image) {
//     initialized = true;

//     im_h = image.shape(0);
//     im_w = image.shape(1);

//     xt::xtensor<double, 3> orientation_maps = calculateOrientationMaps(image);


// }