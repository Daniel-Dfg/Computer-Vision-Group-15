#pragma once

#include "XCamera.hpp"
#include "XPointCloud.hpp"

#include <xtensor/containers/xtensor.hpp>

#include <vector>

/**
 * @brief Calculates the depth errors for the given point cloud, given a set of cameras
 * and a ground truth dataset.
 */
xt::xtensor<double, 1> xcalculate_error(
    const std::vector<const XCamera> &cameras,
    const XPointCloud &point_cloud, const xt::xtensor<double, 2> &ground_truth
);