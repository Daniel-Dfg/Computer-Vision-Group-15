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
    xt::xtensor_fixed<double, xt::xshape<2, 2>> rotmat {
        {-std::sin(angle), std::cos(angle)},
        {std::cos(angle), std::sin(angle)}
    };

    for (size_t i = 0; i < grid_point_count; i++) {
        auto point = xt::round(xt::linalg::dot(rotmat, xt::row(grid_points, i)));

        xt::row(oriented_grid_points, i) = point;
    }
}

xt::xtensor<double, 1> XFastDaisySampler::getDescriptorAtPoint(size_t x, size_t y, double angle) {
    setDescriptorRotation(angle);

    xt::xtensor<double, 2> descriptor = xt::zeros<double>({ grid_point_count, H });

    UintVec2 offset { y + descriptor_size, x + descriptor_size };
    UintVec2 grid_pos = xt::row(oriented_grid_points, 0) + offset;

    xt::row(descriptor, 0) = xt::view(maps,0, xt::all(), grid_pos(0), grid_pos(1));

    for (size_t rq = 0; rq < Q; rq++) {
        for (size_t tq = 0; tq < T; tq++) {
            size_t grid_point_index = rq * T + tq + 1;

            xt::view(grid_pos, xt::all()) = xt::row(oriented_grid_points, grid_point_index) + offset;
            
            xt::view(descriptor, grid_point_index, xt::all()) = xt::view(maps,
                rq, xt::all(), grid_pos(0), grid_pos(1)
            );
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

    auto offsets = points + descriptor_size;

    xt::xtensor<size_t, 2> grid_pos = xt::row(oriented_grid_points, 0) + offsets;
    
    for (size_t i = 0; i < n_points; i++) {
        xt::view(descriptors, i, 0, xt::all()) = xt::view(maps, 0, xt::all(), grid_pos(i, 0), grid_pos(i, 1));
    }

    for (size_t rq = 0; rq < Q; rq++) {
        for (size_t tq = 0; tq < T; tq++) {
            size_t grid_point_index = rq * T + tq + 1;

            xt::view(grid_pos, xt::all()) = xt::row(oriented_grid_points, grid_point_index) + offsets;

            for (size_t i = 0; i < n_points; i++) {
                xt::view(descriptors, i, grid_point_index, xt::all()) = xt::view(maps, rq, xt::all(), grid_pos(i, 0), grid_pos(i, 1));
            }
        }
    }

    descriptors.reshape({ n_points, grid_point_count * H });
    
    // Normalize
    return descriptors / xt::view(xt::sum(descriptors, 1), xt::all(), xt::newaxis());
}

// void XFastDaisySampler::setImage(xt::xtensor<std::uint8_t, 2> image) {
//     initialized = true;

//     im_h = image.shape(0);
//     im_w = image.shape(1);

//     xt::xtensor<double, 3> orientation_maps = calculateOrientationMaps(image);


// }