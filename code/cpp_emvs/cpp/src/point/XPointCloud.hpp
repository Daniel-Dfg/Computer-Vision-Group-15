#pragma once

#include <xtensor/containers/xtensor.hpp>

#include <memory>

struct XPointCloud {
    xt::xtensor<double, 2> points;

    // bool has_precision_scores;
    const std::shared_ptr<xt::xtensor<double, 1>> precision_scores;

    size_t size() const { return points.shape(0); }
};