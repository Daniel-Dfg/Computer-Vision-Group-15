#pragma once

#include "XCamera.hpp"
#include "XPointCloud.hpp"

#include <xtensor/containers/xtensor.hpp>

#include <vector>

xt::xtensor<double, 1> xcalculate_error(
    const std::vector<const XCamera> &cameras,
    const XPointCloud &point_cloud, const xt::xtensor<double, 2> &ground_truth
);