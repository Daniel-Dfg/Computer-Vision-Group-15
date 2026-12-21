#include "xcalculate_error.hpp"

#include "xtensor_kdtree.hpp"
#include "xtensor_op.hpp"

#include <xtensor/views/xview.hpp>
#include <xtensor/views/xindex_view.hpp>

using namespace xt::placeholders;

xt::xtensor<double, 1> xcalculate_error(
    const std::vector<const XCamera> &cameras,
    const XPointCloud &point_cloud, const xt::xtensor<double, 2> &ground_truth
) {
    xt::xtensor<double, 2> errors = xt::empty<double>({ point_cloud.size(), cameras.size() });

    for (size_t i = 0; i < cameras.size(); i++) {
        std::cout << "  Processing camera i = " << i << '\n';

        const XCamera &cam = cameras[i];

        auto cam_points = cam.worldPointsToCameraSpace(point_cloud.points);

        auto depths = xt::col(cam_points, 2);
        auto pixels = xt::view(cam.projectCameraPoints(cam_points), xt::all(), xt::range(_, 2));

        auto truth_cam_points = cam.worldPointsToCameraSpace(ground_truth);

        auto truth_depths = xt::col(truth_cam_points, 2);
        xtop::XTensorKDTree<double> truth_pixels_kdtree {
            xt::view(cam.projectCameraPoints(truth_cam_points), xt::all(), xt::range(_, 2))
        };

        auto [distances, nearest] = truth_pixels_kdtree.KNNSearch(pixels);
        auto has_match = xt::flatten(xt::eval(xt::isfinite(distances)));
        auto matched_truth_depths = xt::index_view(truth_depths, xt::filter(xt::flatten(nearest), has_match));

        auto error = xt::eval((xt::abs(xt::filter(depths, has_match) - matched_truth_depths) / matched_truth_depths));

        xt::view(errors, xt::keep(xt::nonzero(has_match)[0]), i) = error;

        printf("    Error calculated\n");
    }

    printf("  All errors calculated\n");

    return xt::amin(errors, { 1 }, xt::evaluation_strategy::immediate);
}