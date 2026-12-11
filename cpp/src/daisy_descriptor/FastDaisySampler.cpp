#include "FastDaisySampler.hpp"

#include <xtensor/views/xview.hpp>
#include <xtensor/views/xindex_view.hpp>

#include <xtensor/containers/xfixed.hpp>
#include <xtensor/containers/xadapt.hpp>

#include <xtensor-blas/xlinalg.hpp>

#include <cmath>
#include <iostream>
#include <array>

using namespace xt::placeholders;

/* ---- DaisyParameters ---- */

std::ostream& operator<<(std::ostream& os, const DaisyParameters &d) {
    os
        << "DaisyParameters(R="
        << d.R << ", Q=" << d.Q << ", T=" << d.T << ", H=" << d.H << ")\n";

    return os;
}

/* ---- PRIVATE FastDaisySampler ---- */

// xt::xtensor<double, 1> _gaussianKernel1D(double sigma, size_t radius) {
//     auto x = xt::arange(-radius, radius+1);

//     // x^2 here is basically ||x' - x||^2 due to how convolution works
//     auto phi_x = xt::exp(-0.5 / sigma / sigma * x * x);
//     return phi_x / xt::sum(phi_x);
// } 



xt::xtensor<int, 2> FastDaisySampler::calculateGridPoints() {
    // std::cout << grid_points.shape(0) << '\n';
    xt::xtensor<int, 2> points({ grid_point_count, 2 });

    for (size_t rq = 0; rq < Q; rq++) {
        double radius = ((double)rq + 1) / Q * R;

        for (size_t tq = 0; tq < T; tq++) {
            std::cout << "rq = " << rq << " tq = " << tq << '\n';
            double theta = ((double)tq / T) * 2 * M_PI;

            int pt_n = rq * T + tq + 1;

            points(pt_n, 0) = radius * std::sin(theta);
            points(pt_n, 1) = radius * std::cos(theta);
        }
    }

    return points;
}

// xt::xtensor<double, 3> FastDaisySampler::calculateOrientationMaps(const xt::xtensor<std::uint8_t, 2> &image) {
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

// void FastDaisySampler::calculateConvolvedOrientations(const xt::xtensor<double, 3> &orientation_maps) {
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

/* ---- PUBLIC FastDaisySampler ---- */

FastDaisySampler::FastDaisySampler(const DaisyParameters &params, const xt::xtensor<double, 4> maps)
    : R(params.R), Q(params.Q), T(params.T), H(params.H)
    , descriptor_size(std::ceil(R))
    , grid_point_count(params.Q * params.T + 1)
    , grid_points(calculateGridPoints())
    , oriented_grid_points(grid_points)
    , maps(maps)
{
    
}

void FastDaisySampler::setDescriptorRotation(double angle) {
    xt::xtensor_fixed<double, xt::xshape<2, 2>> rotmat {
        {std::sin(angle), std::cos(angle)},
        {std::cos(angle), -std::sin(angle)}
    };

    for (size_t i = 0; i < grid_point_count; i++) {
        xt::xtensor_fixed<int, xt::xshape<2>> point = xt::round(xt::linalg::dot(rotmat, xt::row(grid_points, i)));

        xt::row(oriented_grid_points, i) = point;
    }
}

xt::xtensor<double, 1> FastDaisySampler::getDescriptorAtPoint(size_t x, size_t y, double angle) {
    setDescriptorRotation(angle);

    xt::xtensor<double, 2> descriptor = xt::zeros<double>({ grid_point_count, H });

    xt::xtensor_fixed<size_t, xt::xshape<2>> offset {
        y + descriptor_size, x + descriptor_size
    };

    // std::cout << "map dims = " << maps.shape(0) << ' ' << maps.shape(1) << ' ' << maps.shape(2) << ' ' << maps.shape(3) << '\n';

    // std::cout<<offset<<'\n';
    // std::cout<<oriented_grid_points<<'\n';

    auto a = xt::row(oriented_grid_points, 0) + offset;

    // std::cout << a << '\n';

    xt::xtensor_fixed<size_t, xt::xshape<2>> grid_pos = xt::row(oriented_grid_points, 0) + offset;
    // printf("1.5\n");
    xt::row(descriptor, 0) = xt::view(maps,
        0, xt::all(), grid_pos(0), grid_pos(1)
    );
    // printf("2\n");

    for (size_t rq = 0; rq < Q; rq++) {
        for (size_t tq = 0; tq < T; tq++) {
            // std::cout << "rq = " << rq << " tq = " << tq << '\n';
            size_t grid_point_index = rq * T + tq + 1;

            xt::view(grid_pos, xt::all()) = xt::row(oriented_grid_points, grid_point_index) + offset;
            
            xt::view(descriptor, grid_point_index, xt::all()) = xt::view(maps,
                rq, xt::all(), grid_pos(0), grid_pos(1)
            );
        }
    }

    auto flat = xt::flatten(descriptor);
    double sum = xt::sum<double>(flat)();

    if (sum == 0) {
        return flat;
    } else {
        return xt::eval(flat / sum);
    }
}

xt::xtensor<double, 2> FastDaisySampler::getDescriptorsAtPoints(xt::xtensor<size_t, 2> points, double angle) {
    printf("AAA\n");
    setDescriptorRotation(angle);

    size_t n_points = points.shape(0);
    xt::xarray<double> descriptors(xt::xarray<double>::shape_type({ n_points, grid_point_count, H }));

    auto offsets = points + descriptor_size;
    printf("AAA\n");

    xt::xtensor<size_t, 2> grid_points = xt::row(oriented_grid_points, 0) + offsets;
    printf("AAA\n");

    for (size_t i = 0; i < n_points; i++) {
        std::cout<<i<<'\n';
        xt::view(descriptors, i, 0, xt::all()) = xt::view(maps, 0, xt::all(), grid_points(0, 0), grid_points(0, 1));
    }

    // std::cout<<i<<'\n';
    printf("FNLKJSDHFKLSD\n");

    // xt::xtensor<size_t, 1> all_grid_y = xt::col(grid_points, 0);
    // xt::xtensor<size_t, 1> all_grid_x = xt::col(grid_points, 1);

    // // xt::hstack({ all_grid_x), xt::keep(all_grid_y) })
    // std::cout<<(grid_points)<<'\n';
    // // std::cout<<xt::sum(xt::view(maps, 0, xt::all(), xt::all(), xt::all()))<<'\n';

    // std::cout<<xt::index_view(xt::view(maps, 0, xt::all(), xt::all(), xt::all()), grid_points)<<'\n';
    // std::cout<<xt::index_view(xt::view(maps, 0, xt::all(), xt::all(), xt::all()), {{100, 100}, {200, 200}, {100, 100}, {200, 200}, {100, 100}, {200, 200}})<<'\n';
    // std::cout<<xt::adapt((xt::index_view(xt::view(maps, 0, xt::all(), xt::all(), xt::all()), grid_points)).shape())<<'\n';
    // // std::cout<<xt::view(descriptors, xt::all(), 0, xt::all())<<'\n';
    
    // xt::view(descriptors, xt::all(), 0, xt::all()) = xt::view(maps, 0, xt::all(), xt::keep(all_grid_y), xt::keep(all_grid_x));
    // printf("AAA\n");

    for (size_t rq = 0; rq < Q; rq++) {
        for (size_t tq = 0; tq < T; tq++) {
            // std::cout << "rq = " << rq << " tq = " << tq << '\n';
            size_t grid_point_index = rq * T + tq + 1;

            std::cout<<"gpi = "<<grid_point_index<<'\n';

            xt::view(grid_points, xt::all()) = xt::row(oriented_grid_points, grid_point_index) + offsets;

            printf("111\n");
            
            for (int i = 0; i < n_points; i++) {
                // printf("aa\n");
                std::cout<<"i = "<<i<<'\n';
                xt::view(descriptors, i, grid_point_index, xt::all()) = xt::view(maps, rq, xt::all(), grid_points(i, 0), grid_points(i, 1));
                printf("bb\n");
            }
            // xt::xtensor<size_t, 1> all_grid_x = xt::view(grid_points, xt::all(), 0);
            // xt::xtensor<size_t, 1> all_grid_y = xt::view(grid_points, xt::all(), 1);

            // xt::view(descriptors, xt::all(), grid_point_index, xt::all()) = xt::view(maps, rq, xt::all(), xt::keep(all_grid_x), xt::keep(all_grid_y));
        }
    }

    std::cout<<xt::adapt(descriptors.shape())<<'\n';
    descriptors.reshape({ n_points, grid_point_count * H });
    printf("yupiiii\n");

    return descriptors / xt::view(xt::sum(descriptors, 1), xt::all(), xt::newaxis());

    // xt::xtensor<double, 2> descriptor = xt::zeros<double>({ grid_point_count, H });
}

// void FastDaisySampler::setImage(xt::xtensor<std::uint8_t, 2> image) {
//     initialized = true;

//     im_h = image.shape(0);
//     im_w = image.shape(1);

//     xt::xtensor<double, 3> orientation_maps = calculateOrientationMaps(image);


// }