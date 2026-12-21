#pragma once

#include "XPointCloud.hpp"
#include "XCamera.hpp"

#include "xtensor_kdtree.hpp"

#include <xtensor/containers/xtensor.hpp>

#include <unordered_map>
#include <vector>

class XConsistencyFilter {
    const size_t min_consistent_views;
    const double tolerance_thresh;

    /**
     * @brief Get points in the given set that are confirmed by the given camera.
     */
    auto isConfirmedBy(
        const xt::xtensor<double, 2> &points,
        const XCamera &neighbor_cam,
        const xtop::XTensorKDTree<double> &found_pixels, const xt::xtensor<double, 1> &found_depths
    ) const;

public:
    XConsistencyFilter(
        size_t min_consistent_views,
        double tolerance_thresh
    );
    ~XConsistencyFilter() = default;

    /**
     * @brief Filters point clouds according to a consistency threshold.
     */
    std::unordered_map<size_t, const XPointCloud> const filter(
        const std::unordered_map<size_t, const XPointCloud &> &point_clouds,
        const std::unordered_map<size_t, const XCamera &> &cameras,
        const std::unordered_map<size_t, const std::vector<size_t>> &closest_neighbors
    );
};