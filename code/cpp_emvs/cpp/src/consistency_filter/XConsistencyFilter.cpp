#include "XConsistencyFilter.hpp"

#include "xtensor_op.hpp"

#include <xtensor/views/xview.hpp>
#include <xtensor/views/xindex_view.hpp>
#include <xtensor/views/xmasked_view.hpp>

#include <xtensor/containers/xadapt.hpp>
#include <xtensor/io/xio.hpp>

#include <memory>
#include <utility>

using namespace xt::placeholders;

/* ---- PRIVATE XConsistencyFilter ---- */

auto XConsistencyFilter::isConfirmedBy(
    const xt::xtensor<double, 2> &points,
    const XCamera &neighbor_cam,
    const xtop::XTensorKDTree<double> &found_pixels, const xt::xtensor<double, 1> &found_depths
) const {
    xt::xtensor<size_t, 1> confirmed = xt::zeros<size_t>({ points.shape(0) });

    printf("isConfirmedBy A\n");

    auto cam_points = neighbor_cam.worldPointsToCameraSpace(points);
    auto depths = xt::col(cam_points, 2);

    printf("isConfirmedBy B\n");

    auto in_front = depths > 0;
    auto in_front_indices = xt::nonzero(in_front);

    if (in_front_indices.empty()) return confirmed;

    auto pixels = xt::view(neighbor_cam.projectCameraPoints(cam_points), xt::all(), xt::range(_, 2));
    printf("isConfirmedBy C\n");
    // std::cout << "shape of pixels = " << xt::adapt(pixels.shape()) << '\n';
    // std::cout << "depth of pixels = " << xt::col(pixels, 2) << '\n';
    const auto &[distances, nearest] = found_pixels.KNNSearch(pixels, 1);
    printf("isConfirmedBy D\n");

    auto has_sample = xt::flatten(xt::eval(xt::isfinite(distances)));
    // auto has_sample_indices = xt::nonzero(has_sample);

    printf("isConfirmedBy E\n");
    
    auto in_front_valid = in_front && has_sample;
    printf("isConfirmedBy E.1\n");
    // std::cout << nearest << '\n';
    // std::cout << distances << '\n';
    // auto b = xt::eval(xt::flatten(nearest));
    // std::cout << xt::filter(b, has_sample) << '\n';
    // printf("in_front\n");
    // std::cout << (xt::nonzero(in_front))[0].size() << '\n';
    // printf("has_sample\n");
    // std::cout << has_sample << '\n';
    // std::cout << (xt::nonzero(has_sample))[0].size() << '\n';
    auto nearest_valid = xt::filter(xt::flatten(nearest), in_front_valid);
     printf("isConfirmedBy E.2\n");
    auto stored = xt::index_view(found_depths, nearest_valid);

    printf("isConfirmedBy F\n");
    auto a = xt::eval((xt::abs(xt::filter(depths, in_front) - stored) / stored) <= tolerance_thresh);
    printf("isConfirmedBy G\n");

    xt::filtration(confirmed, a) += 1;
    printf("isConfirmedBy H\n");

    return confirmed;
}

/* ---- PUBLIC XConsistencyFilter ---- */

XConsistencyFilter::XConsistencyFilter(
    size_t min_consistent_views,
    double tolerance_thresh
)
    : min_consistent_views(min_consistent_views)
    , tolerance_thresh(tolerance_thresh)
{}

std::unordered_map<size_t, const XPointCloud> const XConsistencyFilter::filter(
    const std::unordered_map<size_t, const XPointCloud &> &point_clouds,
    const std::unordered_map<size_t, const XCamera &> &cameras,
    const std::unordered_map<size_t, const std::vector<size_t>> &closest_neighbors
) {
    using kd_tree_depth_pair = std::pair<std::unique_ptr<xtop::XTensorKDTree<double>>, xt::xtensor<double, 1>>;

    std::unordered_map<size_t, kd_tree_depth_pair> found;

    printf("A\n");

    for (const auto &[image_id, cloud] : point_clouds) {
        if (cloud.size() > 0) {
            const XCamera &cam = cameras.at(image_id);
            
            // printf("before cam_points\n");
            auto cam_points = cam.worldPointsToCameraSpace(cloud.points);
            // printf("before pixels\n");
            // std::cout << xt::adapt(cam_points.shape()) << '\n';
            // auto pixels = cam.projectCameraPoints(cam_points);
            xt::xtensor<double, 2> pixels = xt::view(cam.projectCameraPoints(cam_points), xt::all(), xt::range(_, 2));
            // std::cout << xt::adapt(pixels.shape()) << '\n';

            // printf("before make pair\n");
            kd_tree_depth_pair a = std::make_pair(
                std::make_unique<xtop::XTensorKDTree<double>>(std::move(pixels)),
                xt::eval(xt::col(cam_points, 2))
            );

            // printf("before emplace\n");
            found.emplace(image_id, std::move(a));
        }
    }

    // found.at(0).first->index.;

    printf("Preprocess done\n");

    std::unordered_map<size_t, const XPointCloud> filtered;

    for (const auto &[image_id, cloud] : point_clouds) {
        std::cout << "image_id = " << image_id << '\n';
        xt::xtensor<size_t, 1> votes = xt::zeros<size_t>({ cloud.size() });
        // printf("B\n");
        for (const auto &other_idx : closest_neighbors.at(image_id)) {
            std::cout << "other_idx = " << other_idx << '\n';

            const auto &[found_pixels, found_depths] = found.at(other_idx);

            // printf("C\n");

            votes += isConfirmedBy(cloud.points, cameras.at(other_idx), *found_pixels, found_depths);
        }

        auto keep = votes >= min_consistent_views;
        // auto scores = cloud.has_precision_scores ? xt::filter(cloud.precision_scores, keep) : 

        xt::xtensor<double, 2> kept_points = xtop::selectRows(cloud.points, keep);
        auto kept_precision_scores = 
            cloud.precision_scores != nullptr
                ? std::make_shared<xt::xtensor<double, 1>>(xtop::selectRows(*cloud.precision_scores, keep))
                : nullptr
        ;

        std::cout << "Kept points = " << kept_points.shape(0) << " of " << cloud.size() << '\n';

        filtered.emplace(image_id, XPointCloud {
            std::move(kept_points), std::move(kept_precision_scores)
        });
    }

    return filtered;
}